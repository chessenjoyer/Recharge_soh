from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from soh.peng.data import read_cells, targets
from soh.peng.evaluation import score_refits, summarize_seeds


def test_heldout_mask_is_independent_of_capacity(tmp_path):
    path = tmp_path / "battery.csv"
    frame = pd.DataFrame({"voltage": [np.nan, 3.2, 3.4, np.inf]})
    source = SimpleNamespace(data=SimpleNamespace(FEATURE_COLS=["voltage"]))
    archive = {"rows_kept": {"battery": 2}, "first_record_index": {"battery": 1}}
    frame.to_csv(path, index=False)
    cells = read_cells([path], archive, source)
    np.testing.assert_array_equal(cells[0].rows, [1, 2])

    frame.assign(capacity=[0, np.nan, 1.8, 2.0]).to_csv(path, index=False)
    np.testing.assert_array_equal(read_cells([path], archive, source)[0].X, cells[0].X)
    with pytest.raises(ValueError, match="capacity"):
        targets(cells, 2.0)


def test_score_per_battery_then_take_median_across_refits(tmp_path):
    # Different cell lengths distinguish the battery macro score from pooled RMSE.
    cells = np.array(["short", "long", "long", "long"])
    truth = np.ones(4)
    records = []
    for seed, error in enumerate((0.2, 0.1, 0.5)):
        estimate = truth.copy()
        estimate[0] -= error
        records.append((seed, np.arange(8), truth, estimate))
    paper = {"peng_best_model": "reference", "peng_best_rmse_pp": 20.0,
             "peng_tabpfn_raw_rmse_pp": 20.0}
    by_seed = score_refits(tmp_path, "example", records, cells, [0, 0, 1, 2], truth, paper)
    summary = summarize_seeds(by_seed).set_index("role")
    assert summary.loc["single", "macro_rmse_pp"] == 0.0
    assert summary.loc["blend", "macro_rmse_pp"] == pytest.approx(10.0)
    assert summary.loc["blend", "macro_mape_pct"] == pytest.approx(10.0)
    assert summary.loc["blend", "rmse_gain_vs_peng_best_pct"] == pytest.approx(50.0)
    forecasts = pd.read_csv(tmp_path / "test_predictions.csv")
    assert not forecasts.duplicated(["seed", "cell", "original_row"]).any()
    assert len(forecasts) == len(truth) * len(records)
