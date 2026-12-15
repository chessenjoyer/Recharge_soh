from types import SimpleNamespace

import numpy as np
import pandas as pd

from soh.yohannes.chemistry_data import FOLDERS, SIGNALS, build_split


def test_forecast_uses_only_preceding_complete_charges(tmp_path):
    directory = tmp_path / "DataSet" / FOLDERS["NCM"] / "PS-BO Window Selected"
    directory.mkdir(parents=True)
    cells = ["train_cell", "valid_cell", "test_cell"]
    loader = SimpleNamespace(
        get_dataset_config=lambda *args, **kwargs: {"nominal_capacity": 2.0, "is_already_normalized": False},
        perform_cell_split=lambda cfg: [[c] for c in cells],
        DataProcessor=lambda args: None,
    )
    signals = np.random.default_rng(42).normal(size=(24, 7))
    for cell in cells:
        pd.DataFrame(signals, columns=SIGNALS).assign(Capacity=1.9).to_csv(directory / f"{cell}.csv", index=False)
    before, _, _ = build_split(tmp_path, "NCM", "online", loader)
    completed_before, _, _ = build_split(tmp_path, "NCM", "after_charge", loader)
    path = directory / "test_cell.csv"
    altered = pd.read_csv(path)
    altered.loc[8:, SIGNALS] += 7
    altered.loc[:, "Capacity"] = np.linspace(1.4, 1.8, len(altered))
    altered.to_csv(path, index=False)
    after, labels, _ = build_split(tmp_path, "NCM", "online", loader)
    completed_after, _, _ = build_split(tmp_path, "NCM", "after_charge", loader)
    for part in ("train", "valid"):
        np.testing.assert_allclose(before[part], after[part])
    # Online sample index 7 predicts source row 8, while using features through row 7 only.
    np.testing.assert_allclose(before["test"][:8], after["test"][:8], atol=1e-6)
    assert not np.allclose(before["test"][8], after["test"][8])
    assert labels["test"].cycle.iloc[7] == 8
    np.testing.assert_allclose(completed_before["test"][:8], completed_after["test"][:8], atol=1e-6)
    assert not np.allclose(completed_before["test"][8], completed_after["test"][8])
