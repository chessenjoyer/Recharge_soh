import numpy as np
import pandas as pd
import pytest

from benchmarks.peng_cell_stack import paired_intervals
from soh.blend_selection import cell_bagged_weights


def test_equal_battery_weight_and_sparse_nonnegative_solution():
    rng = np.random.default_rng(42)
    cells = np.repeat(np.arange(8), 3)
    target = rng.uniform(.75, 1, len(cells))
    forecasts = target[:, None] + rng.normal(0, .03, (len(cells), 8))
    first = cell_bagged_weights(forecasts, target, cells)
    copies = np.concatenate((np.arange(len(cells)), np.tile(np.flatnonzero(cells == 1), 10)))
    repeat = cell_bagged_weights(forecasts[copies], target[copies], cells[copies])
    np.testing.assert_allclose(first, repeat, atol=1e-7)
    assert 0 < np.count_nonzero(first) <= 5 and first.min() >= 0
    np.testing.assert_allclose(first.sum(), 1.0)


def test_invalid_oof_input_fails_closed():
    with pytest.raises(ValueError, match="batteries"):
        cell_bagged_weights([[1], [1]], [1, 1], ["a", "b"])
    with pytest.raises(ValueError, match="Invalid"):
        cell_bagged_weights([[1], [np.nan], [1]], [1, 1, 1], ["a", "b", "c"])


def test_paired_interval_preserves_equal_group_weight_and_all_seeds():
    rows = []
    for group, count, effect in (("small", 2, 0.5), ("large", 7, -1.5)):
        for cell in range(count):
            for seed in range(5):
                for method, difference in (("heldout_single", 0), ("heldout_blend", effect), ("cell_stack", effect)):
                    value = 3 + cell + seed / 10 + difference
                    rows.append(dict(unit=group, cell=str(cell), seed=seed, model=method, rmse_pp=value, mape_pct=value))
    result = paired_intervals(pd.DataFrame(rows), draws=80)
    np.testing.assert_allclose(result[["change", "lower_95", "upper_95"]], -0.5)
