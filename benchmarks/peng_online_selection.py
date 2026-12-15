"""Select one ensemble per Peng group on validation cells, then score it on test cells."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from soh.constants import PROCESSED_RESULTS
from soh.peng.evaluation import paired_intervals
from soh.peng.protocol import locked


METHODS = (
    "peng_conditional_blend", "peng_innovation_filter", "peng_charge_partition",
    "peng_robust_boost", "peng_within_cell", "peng_health_marker", "peng_increment_observer",
    "peng_cell_mixup",
)
METRICS = ["rmse_pp", "mape_pct"]
CURRENT = ["val_current_" + k for k in METRICS]
SELECTED = ["val_selected_" + k for k in METRICS]
KEY = ["group", "seed", "cell"]


def select(root, out, methods=METHODS):
    """Maximise the smaller relative gain in RMSE and MAPE. Ties keep the earlier method."""
    baseline = pd.read_csv(root / "peng_cnn_blend/by_group_validation.csv").set_index("group", verify_integrity=True)
    reference = baseline[["selected_val_rmse", "selected_val_mape"]].set_axis(CURRENT, axis=1)
    if len(reference) != 11 or not np.isfinite(reference).all().all() or (reference <= 0).any().any():
        raise ValueError("Invalid reference validation scores")
    plan = {group: {"method": "current", "config": {}} for group in reference.index}
    best = pd.Series(0., index=reference.index)
    options = []
    for method in methods:
        scores = pd.read_csv(root / method / "validation_summary.csv").set_index("group", verify_integrity=True)
        configs = json.loads((root / method / "plans.json").read_bytes())
        if set(reference.index) != set(scores.index) or set(configs) != set(scores.index):
            raise ValueError(f"{method}: validation groups differ")
        scores = scores.loc[reference.index]
        np.testing.assert_allclose(scores[CURRENT], reference, rtol=0, atol=1e-8)
        if not np.isfinite(scores[SELECTED]).all().all() or (scores[SELECTED] < 0).any().any():
            raise ValueError(f"{method}: invalid candidate scores")
        gain = 1.0 - scores[SELECTED].to_numpy() / reference.to_numpy()
        min_gain = gain.min(axis=1)
        options.append(scores.assign(method=method, min_gain=min_gain).reset_index())
        for group, value in zip(reference.index, min_gain, strict=True):
            if value > best[group] + 1e-9:
                best[group] = value
                plan[group] = {"method": method, "config": configs[group]}
    locked(out / "plans.json", plan)
    table = pd.concat(options, ignore_index=True)
    table.to_csv(out / "validation_candidates.csv", index=False)
    summary = reference.copy()
    summary["method"] = [plan[g]["method"] for g in summary.index]
    for g, method in summary.method.items():
        values = reference.loc[g].to_numpy()
        if method != "current":
            values = table.loc[(table.group == g) & (table.method == method), SELECTED].iloc[0].to_numpy()
        summary.loc[g, SELECTED] = values
    summary.to_csv(out / "validation_summary.csv")


def load_test_baseline(root):
    """Check that all five seeds use the same cells and cycle counts as Peng's seed 0."""
    roster = pd.read_csv(root / "selections/peng_test_roster.csv").set_index(["group", "cell"], verify_integrity=True)
    if len(roster) != 82 or roster.rows.sum() != 68119 or (roster.rows <= 0).any():
        raise ValueError("Invalid reference test roster")
    expected = pd.concat([roster.rows] * 5, keys=range(5), names=["seed"]).reorder_levels(KEY).sort_index()
    baseline = pd.read_csv(root / "peng_cnn_blend/by_cell.csv").query("method == 'selected'")
    base = baseline.set_index(KEY, verify_integrity=True)[["rows", *METRICS]].sort_index()
    if not base.rows.equals(expected):
        raise ValueError("Test batteries, seeds or cycle counts differ from Peng's archive")
    if not np.isfinite(base[METRICS]).all().all() or (base[METRICS] < 0).any().any():
        raise ValueError("Invalid baseline test scores")
    return base


def score(root, out):
    plan = json.loads((out / "plans.json").read_bytes())
    summary = pd.read_csv(out / "validation_summary.csv").set_index("group", verify_integrity=True)
    base = load_test_baseline(root)
    if set(plan) != set(summary.index) or set(plan) != set(base.index.get_level_values("group")):
        raise ValueError("Incomplete locked group plan")
    if any(plan[g]["method"] != method for g, method in summary.method.items()):
        raise ValueError("Validation summary and locked plan differ")
    results = base.copy()
    for method, groups in summary.groupby("method"):
        names = groups.index
        if method == "current":
            continue
        configs = json.loads((root / method / "plans.json").read_bytes())
        if any(configs[g] != plan[g]["config"] for g in names):
            raise ValueError(f"Changed frozen model configuration: {method}")
        raw = pd.read_csv(root / method / "test_cells.csv")
        role = "model" if "model" in raw else "method"
        raw = raw[raw.group.isin(names)].set_index(KEY)
        previous = raw.loc[raw[role].isin(["current", "baseline"])].sort_index()
        fresh = raw.loc[raw[role] == "selected"].sort_index()
        ref = base.loc[base.index.get_level_values("group").isin(names)]
        if not previous.index.equals(ref.index) or not fresh.index.equals(ref.index):
            raise ValueError(f"Different test keys: {method}")
        np.testing.assert_allclose(previous[METRICS], ref[METRICS], rtol=0, atol=2e-6)
        np.testing.assert_array_equal(previous.rows, ref.rows)
        np.testing.assert_array_equal(fresh.rows, ref.rows)
        if not np.isfinite(fresh[METRICS]).all().all() or (fresh[METRICS] < 0).any().any():
            raise ValueError(f"Invalid test scores: {method}")
        results.loc[fresh.index, METRICS] = fresh[METRICS].to_numpy()
    cells = pd.concat([base.assign(model="current"), results.assign(model="selected")]).reset_index()
    cells.to_csv(out / "test_cells.csv", index=False)
    seeds = cells.groupby(["group", "seed", "model"])[METRICS].mean()
    seeds.to_csv(out / "test_by_seed.csv")
    test = seeds.groupby(["group", "model"]).median()
    for role in ("current", "selected"):
        summary = summary.join(test.xs(role, level="model").add_prefix(f"test_{role}_"), validate="one_to_one")
    paper = pd.read_csv(root / "selections/published_peng.csv").set_index("group")[["model", "rmse_pp"]]
    summary.join(paper.add_prefix("paper_"), validate="one_to_one").to_csv(out / "comparison.csv")
    paired_intervals(cells.rename(columns={"group": "unit"}), models=("selected",),
                     reference="current").to_csv(out / "paired_intervals.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROCESSED_RESULTS)
    parser.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "peng_online_selection")
    parser.add_argument("--stage", choices=("all", "select", "score"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("select", "all"):
        select(args.root, args.output)
    if args.stage in ("score", "all"):
        score(args.root, args.output)


if __name__ == "__main__":
    main()
