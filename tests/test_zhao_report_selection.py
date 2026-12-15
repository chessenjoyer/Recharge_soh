import shutil

import pandas as pd
import pytest

from benchmarks.update_blend_readme import released_protocols, selected_zhao
from soh.constants import PROCESSED_RESULTS


def test_zhao_uses_requested_results_and_validation_choice_even_if_test_worsens(tmp_path):
    baseline = released_protocols(PROCESSED_RESULTS)["Zhao PGKAN · online"]
    groups, recipes = baseline
    assert selected_zhao(baseline, tmp_path) is baseline
    run = tmp_path / "pgkan_age_residual"
    run.mkdir()
    for name in ("comparison.csv", "validation.csv", "plans.json"):
        shutil.copyfile(PROCESSED_RESULTS / run.name / name, run / name)
    (tmp_path / "author_refit").mkdir()
    shutil.copyfile(PROCESSED_RESULTS / "author_refit/pgkan_online.csv", tmp_path / "author_refit/pgkan_online.csv")

    comparison = pd.read_csv(run / "comparison.csv").set_index("group")
    comparison.loc["XJTU", "test_selected_rmse_pp"] = 9.
    comparison.to_csv(run / "comparison.csv")
    selected, selected_recipes = selected_zhao(baseline, tmp_path)
    before = groups.set_index("group")
    after = selected.set_index("group")
    for group in ("XJTU", "TJU"):
        assert after.at[group, "our_val_rmse"] == pytest.approx(comparison.at[group, "val_selected_rmse_pp"])
        assert after.at[group, "our_rmse"] == pytest.approx(comparison.at[group, "test_selected_rmse_pp"])
        assert "сплайновый Ridge + HistGB по остаткам` 20%" in selected_recipes[group]
        assert "HistGB по остаткам" not in recipes[group]
    pd.testing.assert_frame_equal(after.loc[["HUST", "MIT"]], before.loc[["HUST", "MIT"]])
    fixed = [col for col in before if col.startswith(("author_", "paper_", "single_"))]
    pd.testing.assert_frame_equal(after[fixed], before[fixed])
