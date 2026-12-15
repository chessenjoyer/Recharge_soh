import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from soh.peng.data import Cell
from soh.peng.liu_models import fit_predict, matrices, stopping_data


def test_liu_training_pairs_stay_in_the_sample_and_test_needs_no_capacity(tmp_path):
    def cell(name, x, rows):
        path = tmp_path / (name + ".csv")
        return Cell(name, path, np.asarray(x, float)[:, None], np.asarray(rows))
    a = cell("a", [10, 20, 30, 40], [0, 1, 2, 4])
    b = cell("b", [50, 60], [0, 1])
    query = cell("test", [15, 25, 40], [0, 1, 2])
    for c in (a, b):
        pd.DataFrame({"capacity": np.ones(c.rows.max()+1)}).to_csv(c.path, index=False)
    ids = np.array([4, 2, 0, 5, 3])
    author = SimpleNamespace(context_cap=5, data=SimpleNamespace(FEATURE_COLS=["voltage"]),
                             subsample=lambda *args: (ids, None),
                             build_xy=lambda z, *_: np.column_stack([z, np.arange(len(z))/200]))
    manifest = {"sample_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(), "rows": 5}
    x, y, partners, q = matrices([a, b], [query], author, 1., 0, manifest, "cpu")
    # Only b0 -> b1 is a real adjacent pair in this shuffled training sample.
    np.testing.assert_array_equal(partners, [3, 1, 2, 3, 4])
    assert not query.path.exists()
    torch.testing.assert_close(q[:, 0], torch.tensor([-.8, -.4, .2]))
    query.X[-1] = 1e6
    x2, y2, partners2, q2 = matrices([a, b], [query], author, 1., 0, manifest, "cpu")
    for left, right in [(x, x2), (y, y2), (partners, partners2), (q[:2], q2[:2])]:
        torch.testing.assert_close(left, right)
    with pytest.raises(ValueError, match="overlap"):
        matrices([a, b], [a], author, 1., 0, manifest, "cpu")


def test_inner_stop_uses_only_original_context_and_fits_its_own_scaler(tmp_path):
    source = []
    for i, name in enumerate("abcde"):
        path = tmp_path / f"{name}.csv"
        pd.DataFrame({"capacity": np.arange(4) + 4*i + 1}).to_csv(path, index=False)
        source.append(Cell(name, path, np.arange(4.)[:, None]+4*i, np.arange(4)))
    selected = np.array([14, 0, 19, 2, 6, 10, 4, 16, 12, 8])
    api = SimpleNamespace(context_cap=10, subsample=lambda *args: (selected, None),
                          data=SimpleNamespace(FEATURE_COLS=["v"]),
                          build_xy=lambda x, *_: np.column_stack((x, np.arange(len(x))/200)))
    manifest = {"rows": 10, "sample_sha256": hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest()}
    data, labels, ids, split = stopping_data(source, api, 1., 0, manifest, "cpu")
    assert set(split["fit_cells"]).isdisjoint(ids)
    assert set(ids) == set(split["stop_cells"])
    np.testing.assert_array_equal(np.sort(np.r_[data[1].numpy().ravel(), labels]), np.sort(selected + 1))
    for c in source:
        if c.cell_id in ids:
            c.X += 1000
    changed, *_ = stopping_data(source, api, 1., 0, manifest, "cpu")
    torch.testing.assert_close(data[0], changed[0])
    assert (changed[3][:, 0] > 1).all()


def test_early_stopping_plateau_counts_from_first_best(monkeypatch):
    class Constant(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(1.))

        def forward(self, x):
            return self.bias.expand(len(x), 1)

    monkeypatch.setitem(sys.modules, "Model.PIKAN_opt",
                        SimpleNamespace(LR_Scheduler=lambda *args: SimpleNamespace(step=lambda: None)))
    x = torch.zeros(4, 2)
    data = x, torch.ones(4, 1), torch.arange(4), x[:2]
    result = fit_predict("MLP", Constant, data, 0, "cpu", 200, 30,
                         monitor=(np.ones(2), ["cell_a", "cell_b"], 20))
    assert result["best_epoch"] == 1 and result["stopped_epoch"] == 21
    assert result["curve_rmse_pp"] == [0.] * 21
    final = fit_predict("MLP", Constant, data, 0, "cpu", 200, 30, limit=result["best_epoch"])
    np.testing.assert_array_equal(final, np.ones(2))


def test_trend_is_prefix_invariant_and_resets_on_missing_cycle():
    from benchmarks.peng_causal_stack import trend
    x = np.array([.95, .94, .96, .92, .91, .85, .87, .80])
    rows = np.array([1, 2, 3, 5, 6, 1, 2, 3])
    out = trend(x, rows, [slice(0, 5), slice(5, 8)], 3)
    expected = []
    for i,z in enumerate(x):
        if i in (0,3,5):
            level, slope = z, 0.
        else:
            prior = level + .9*slope
            delta = z-prior
            level, slope = prior+.5*delta, .9*slope+.125*delta
        expected.append(level)
    np.testing.assert_allclose(out, expected)
    np.testing.assert_allclose(trend(x[:4], rows[:4], [slice(0,4)], 3), out[:4])


def test_lag_compensation_resets_and_never_uses_future_cycles():
    from soh.peng.history import lag_corrected_level

    x = np.array([.90, .92, .91, .87, .86, .84, .83])
    rows = np.array([0, 1, 2, 4, 5, 0, 1])
    for downward in (False, True):
        prediction = lag_corrected_level(x, rows, [slice(0,5), slice(5,7)], 4, downward)
        np.testing.assert_allclose(prediction[[0,3,5]], x[[0,3,5]])
        prefix = lag_corrected_level(x[:2], rows[:2], [slice(0,2)], 4, downward)
        np.testing.assert_allclose(prefix, prediction[:2])


def test_trajectory_features_and_forecast_use_only_available_query_history(tmp_path):
    from soh.peng.trajectory import TRAJECTORY, predictions
    rng = np.random.default_rng(31)
    source = []
    for i in range(4):
        x = rng.normal(size=(30, 16))
        c = Cell(str(i), tmp_path/f"{i}.csv", x, np.arange(len(x)))
        pd.DataFrame({"capacity": 1.8+.01*x[:,0]}).to_csv(c.path, index=False)
        source.append(c)
    q = Cell("unseen", tmp_path/"absent.csv", rng.normal(size=(20,16)), np.arange(20))
    api = SimpleNamespace(context_cap=120, subsample=lambda i,*args:(i,None))
    reference = predictions(source, [q], api, 0, None, 2., TRAJECTORY)
    q.X[10:] = 10000.
    changed = predictions(source, [q], api, 0, None, 2., TRAJECTORY)
    for name in TRAJECTORY:
        np.testing.assert_allclose(changed[name][:10], reference[name][:10])
