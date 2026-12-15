import json
from shutil import copyfile

import pandas as pd
import pytest

from benchmarks.peng_online_selection import CURRENT, SELECTED, load_test_baseline, score, select
from soh.constants import PROCESSED_RESULTS


@pytest.mark.parametrize("damage", ["missing_battery", "cycle_count", "missing_rmse"])
def test_score_rejects_an_incomplete_macro_average(tmp_path, damage):
    roster = "selections/peng_test_roster.csv"
    (tmp_path / roster).parent.mkdir()
    copyfile(PROCESSED_RESULTS / roster, tmp_path / roster)
    path = "peng_cnn_blend/by_cell.csv"
    (tmp_path / path).parent.mkdir()
    baseline = pd.read_csv(PROCESSED_RESULTS / path).query("method == 'selected'").copy()
    if damage == "missing_battery":
        baseline = baseline[baseline.cell != "2C_battery-4"]
    elif damage == "cycle_count":
        baseline.iloc[0, baseline.columns.get_loc("rows")] += 1
    else:
        baseline.iloc[0, baseline.columns.get_loc("rmse_pp")] = float("nan")
    baseline.to_csv(tmp_path / path, index=False)
    with pytest.raises(ValueError, match="Peng's archive|Invalid baseline test scores"):
        load_test_baseline(tmp_path)


def test_score_requires_a_validation_method_for_each_test_group(tmp_path):
    source = PROCESSED_RESULTS / "peng_online_selection"
    copyfile(source / "plans.json", tmp_path / "plans.json")
    summary = pd.read_csv(source / "validation_summary.csv")
    summary.loc[summary.method != "current", "method"] = None
    summary.to_csv(tmp_path / "validation_summary.csv", index=False)
    with pytest.raises(ValueError, match="Validation summary and locked plan differ"):
        score(PROCESSED_RESULTS, tmp_path)
    assert not (tmp_path / "test_cells.csv").exists()


def test_select_reads_validation_only_and_requires_both_metrics(tmp_path):
    base = tmp_path / "peng_cnn_blend"
    base.mkdir()
    groups = [f"g{i}" for i in range(11)]
    baseline = pd.DataFrame({"group": groups, "selected_val_rmse": 1., "selected_val_mape": 1.})
    baseline.to_csv(base / "by_group_validation.csv", index=False)
    for name in ("only_rmse", "balanced", "equal"):
        path = tmp_path / name
        path.mkdir()
        scores = pd.DataFrame(1., index=pd.Index(groups, name="group"), columns=CURRENT + SELECTED)
        if name == "only_rmse":
            scores.loc[:, SELECTED] = [.5, 1.05]
        else:
            scores.loc["g0", SELECTED] = [.9, .8]
        scores.to_csv(path / "validation_summary.csv")
        (path / "plans.json").write_text(json.dumps({g: {"method_seed": 12} for g in groups}))
    output = tmp_path / "summary"
    output.mkdir()
    select(tmp_path, output, ("only_rmse", "balanced", "equal"))
    plans = json.loads((output / "plans.json").read_bytes())
    assert plans["g0"] == {"method": "balanced", "config": {"method_seed": 12}}
    assert plans["g1"]["method"] == "current"
    with pytest.raises(ValueError, match="Protocol changed"):
        select(tmp_path, output, ("only_rmse",))
