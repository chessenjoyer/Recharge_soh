from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from benchmarks.peng_pipeline import build_features
from soh import architecture_search as search
from soh.blend_selection import select_blend
from soh.constants import SOH_ARCHITECTURES
from soh.cycle_data import SIGNALS, InputScaler, feature_matrix
from soh.soh_models import fit_model, predict_model


def sensor_rows():
    x = np.arange(8, dtype=float)[:, None] * np.linspace(1, 3, len(SIGNALS))
    frame = pd.DataFrame(x, columns=SIGNALS)
    frame.iloc[1, 0] = np.nan
    return frame


@pytest.mark.parametrize("feature_set", ["raw", "srl", "history"])
def test_online_prefix_and_offline_age_have_different_availability(feature_set):
    sensors = sensor_rows()
    prefix = sensors.iloc[:4]
    suffix = sensors.iloc[4:].copy() * 100
    extended = pd.concat((prefix, suffix), ignore_index=True)
    fit = InputScaler.fit(feature_matrix(sensors + 1, "online", feature_set), "online")
    prefix_x = fit.transform(feature_matrix(prefix, "online", feature_set))
    full_x = fit.transform(feature_matrix(extended, "online", feature_set))
    np.testing.assert_array_equal(prefix_x, full_x[:4])
    assert search.audit_prefixes(extended, "test", feature_set)[1]["relative_age_rows_changed"] == 3
    assert search.audit_prefixes(extended, "test", feature_set)[1]["offline_sensor_rows_changed"] > 0
    scaled_only = feature_matrix(prefix, "offline_scaling", feature_set)
    np.testing.assert_array_equal(scaled_only[:, -1], prefix_x[:, -1])
    np.testing.assert_array_equal(scaled_only[:, :-1], feature_matrix(prefix, "offline", feature_set)[:, :-1])


def test_search_freezes_both_protocols_before_opening_held_out_targets(tmp_path, monkeypatch):
    root = tmp_path / "source"
    data = root / "Data"
    data.mkdir(parents=True)
    paths = [data / f"{i}.csv" for i in range(4)]
    for i, path in enumerate(paths):
        (sensor_rows() + i).assign(capacity=2.0 - np.arange(8) * .01).to_csv(path, index=False)
    development, held_out = paths[:3], paths[3:]
    output = tmp_path / "out"
    args = SimpleNamespace(audit_only=False, skip_test=False, mode="both", features="raw", epochs=1,
                           seeds=[42], tabpfn_checkpoint=None, blend=True)
    monkeypatch.setattr(search, "cohort_files", lambda label, source: (development, held_out, 2.0))
    capacity_reader = search.targets
    sensors_reader = search.read_sensors

    def assert_protocols_locked():
        for mode in ("online", "offline"):
            assert (output / "test" / mode / "selection.json").is_file()
            assert (output / "test" / mode / "model.joblib").is_file()

    def guarded_targets(files, nominal):
        if set(files) & set(held_out):
            assert_protocols_locked()
        return capacity_reader(files, nominal)

    def guarded_sensors(path):
        if path in held_out:
            assert_protocols_locked()
        return sensors_reader(path)

    monkeypatch.setattr(search, "targets", guarded_targets)
    monkeypatch.setattr(search, "read_sensors", guarded_sensors)
    scores, audit = search.run_group("test", root, output, args, SOH_ARCHITECTURES[:1], torch.device("cpu"), None)
    assert {row["mode"] for row in scores} == {"online", "offline"}
    assert all(row["scored_rows"] == 8 for row in scores)
    assert all(row["online_rows_changed"] == 0 for row in audit)

    # A saved online model accepts a prefix CSV and needs no capacity column.
    prefix = Path(tmp_path) / "prefix.csv"
    sensor_rows().iloc[:4].to_csv(prefix, index=False)
    full = pd.read_csv(held_out[0]).iloc[:, :-1]
    full.iloc[:4] = sensor_rows().iloc[:4]
    unlabeled = Path(tmp_path) / "full.csv"
    full.to_csv(unlabeled, index=False)
    model_dir = output / "test/online"
    a = search.predict_csv(model_dir, prefix, blend=True)
    b = search.predict_csv(model_dir, unlabeled, blend=True)
    np.testing.assert_allclose(a.soh, b.soh.iloc[:4], atol=1e-7, rtol=0)


def test_blend_improves_on_complementary_out_of_fold_errors():
    y = np.linspace(0.8, 1, 8)
    predictions = {"ridge": y[None] + 0.03, "candidate": y[None] - 0.03}
    weights, objective = select_blend(predictions, y, np.repeat(["a", "b"], 4), "ridge")
    assert weights == {"ridge": 0.5, "candidate": 0.5}
    assert objective < 1e-10


def test_peng_feature_layout_moves_only_the_age_column():
    # Peng places age after the raw signals, before the derived history features.
    source = SimpleNamespace(data=SimpleNamespace(FEATURE_COLS=["voltage"]), build_xy=lambda x, view, _: (
        np.column_stack((x, np.arange(len(x)) / 200, x - x[0]))
    ))
    cell = SimpleNamespace(X=np.array([[1.0], [2.0], [3.0]]))
    x = build_features([cell], np.array([1.0]), np.array([2.0]), ("srl",), source)["srl"]
    np.testing.assert_allclose(x, [[-1, 0, 0], [0, 1, .005], [1, 2, .01]])
    native = build_features([cell], np.array([1.0]), np.array([2.0]), ("srl",), source, age_last=False)["srl"]
    np.testing.assert_array_equal(native, x[:, [0, 2, 1]])


def test_context_training_does_not_pair_cycles_across_gaps():
    from dataclasses import replace

    context = np.array([[0.0, 0.0], [0.1, 0.02], [0.2, 0.03]], dtype=float)
    targets = np.array([0.97, 0.96, 0.95], dtype=float)
    cells = np.array(["first", "first", "second"])
    cycles = np.array([0, 4, 5])
    pinn = next(config for config in SOH_ARCHITECTURES if config.family == "wang" and config.direction)
    args = dict(epochs=1, seed=42, device=torch.device("cpu"), kan=None, cycles=cycles)
    a = fit_model(pinn, context, targets, cells, **args)
    b = fit_model(replace(pinn, direction=0), context, targets, cells, **args)
    np.testing.assert_allclose(predict_model(a, context), predict_model(b, context), atol=0, rtol=0)
