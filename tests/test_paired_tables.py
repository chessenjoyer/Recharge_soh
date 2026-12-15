import pytest
import pandas as pd

from benchmarks.update_blend_readme import article_cells, overall_scores, validation_cells
from soh.metrics import pool_error_summaries, pooled_scores, summarize


def test_pooled_validation_gives_each_cycle_equal_weight():
    # Three exact cycles from one cell and one missed cycle from a second cell.
    rmse, mape = pooled_scores([1., 1., 1., .5], [1., 1., 1., .4])
    assert rmse == pytest.approx(5.)
    assert mape == pytest.approx(5.)
    summary = pd.DataFrame({"rows": [3, 1], "rmse_pp": [0., 10.], "mape_pct": [0., 20.]})
    pooled = pool_error_summaries(summary)
    assert pooled.rows == 4
    assert pooled.rmse_pp == pytest.approx(rmse)
    assert pooled.mape_pct == pytest.approx(mape)


def test_missing_validation_does_not_change_test_ranking():
    row = {
        "paper_rmse_pp": 1.0, "paper_mape_pct": 1.7,
        "paper_rmse_digits": 4, "paper_mape_digits": 4,
        "comparable_rmse": True, "comparable_mape": True,
        "blend_val_rmse": 1.1, "blend_val_mape": 1.3,
        "blend_rmse": 1.2, "blend_mape": 1.5,
        "single_val_rmse": 1.0, "single_val_mape": 1.4,
        "single_rmse": 1.3, "single_mape": 1.8,
    }
    author, blend, single = article_cells(row, "blend", "single")
    assert author == ("—", "**1,0000** / 1,7000")
    assert blend == ("1,1000 / **1,3000**", "1,2000 / **1,5000**")
    assert single == ("**1,0000** / 1,4000", "1,3000 / 1,8000")


def test_partial_pair_is_not_silently_rendered_as_missing():
    with pytest.raises(ValueError, match="Incomplete RMSE / MAPE"):
        validation_cells({"blend_val_rmse": 0.0}, ["blend"])


def test_overview_pools_all_validation_cycles_and_preserves_test_protocol():
    groups = pd.DataFrame({
        "validation_rows": [3, 1],
        "our_val_rmse": [0., 10.], "our_val_mape": [0., 20.],
        "our_rmse": [1., 3.], "our_mape": [4., 8.],
    })
    result = overall_scores(groups)
    assert (result.our_val_rmse, result.our_val_mape) == pytest.approx((5., 5.))
    assert (result.our_rmse, result.our_mape) == pytest.approx((2., 6.))


def test_macro_rejects_unassigned_battery_and_misaligned_rows():
    with pytest.raises(ValueError, match="Missing battery ID"):
        summarize(["a", None], [.6, .9], [.6, .5])
    with pytest.raises(ValueError, match="different row indices"):
        summarize(["a", "a"], pd.Series([.6, .9], index=[0, 1]), pd.Series([.9, .6], index=[1, 0]))


@pytest.mark.parametrize("rows,rmse,mape", [(2.25, 1, 2), (2, -1, 2), (2, 1, float("nan"))])
def test_invalid_parts_cannot_produce_a_pooled_score(rows, rmse, mape):
    with pytest.raises(ValueError):
        pool_error_summaries(pd.DataFrame([{"rows": rows, "rmse_pp": rmse, "mape_pct": mape}]))
