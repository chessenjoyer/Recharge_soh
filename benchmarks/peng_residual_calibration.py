"""Fit an online residual calibration on Peng development cells and replay the held-out test."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.blend_selection import mix
from soh.constants import PROCESSED_RESULTS
from soh.metrics import summarize
from soh.peng.charge_reference import CurrentEnsemble, postprocess
from soh.peng.cnn_forecasts import add_cnn, validation_frames
from soh.peng.data import read_cells
from soh.peng.evaluation import paired_intervals
from soh.peng.protocol import locked
from soh.peng.residual_calibration import METRICS, correct, select
from soh.peng.run_data import load_groups


RELEASE = PROCESSED_RESULTS / "peng_cnn_blend"


def release_prediction(frame, recipe):
    features = frame.drop(columns="target")
    return postprocess(mix(features, recipe["weights"]), features, recipe["postprocessing"])


def charge_shift(group):
    """Compare the first five charges per battery, separately from model selection."""
    holdout = read_cells(group.test_paths, group.roster, group.api)
    train = np.stack([np.median(cell.X[:5], axis=0) for cell in group.train])
    center = np.median(train, axis=0)
    spread = np.subtract(*np.percentile(train, [75, 25], axis=0))
    usable = spread > 0
    names = np.asarray(group.api.data.FEATURE_COLS)[usable]
    if not len(names):
        raise ValueError(f"No varying sensor features in {group.name}")
    lower, upper = train.min(axis=0)[usable], train.max(axis=0)[usable]
    for cell in holdout:
        x = np.median(cell.X[:5], axis=0)[usable]
        z = abs(x - center[usable]) / spread[usable]
        yield dict(group=group.name, cell=cell.cell_id, observed_cycles=min(len(cell.X), 5),
                   features=len(names), median_abs_shift_iqr=np.median(z),
                   features_outside_development_range=np.count_nonzero((x < lower) | (x > upper)),
                   largest_shift_feature=names[np.argmax(z)])


def validate(artifacts, forecasts, out, recipes):
    published = pd.read_csv(RELEASE / "by_group_validation.csv").set_index("group")
    plans, rows = {}, []
    for group, frame, _, _ in validation_frames(artifacts, forecasts, CurrentEnsemble()):
        x = release_prediction(frame, recipes[group.name]["selected"])
        y = frame.target.to_numpy()
        cells = frame.index.get_level_values("cell").to_numpy()
        plan, candidates = select(x, y, cells, group.folds)
        reference = published.loc[group.name]
        np.testing.assert_allclose(
            [candidates[0]["rmse_pp"], candidates[0]["mape_pct"], len(x), len(set(cells))],
            reference[["selected_val_rmse", "selected_val_mape", "validation_rows", "validation_cells"]],
            rtol=0, atol=2e-6,
        )
        plans[group.name] = plan
        rows.extend(dict(group=group.name, validation_rows=len(x), validation_cells=len(set(cells)),
                         selected=c["share"] == plan["share"], **c) for c in candidates)
        print(f"Validation {group.name}: share={plan['share']}", flush=True)
    if len(plans) != 11 or set(plans) != set(recipes):
        raise ValueError("Incomplete validation")
    locked(out / "plans.json", plans)
    pd.DataFrame(rows).to_csv(out / "validation.csv", index=False)


def score(artifacts, forecasts, out, recipes):
    plans = json.loads((out / "plans.json").read_bytes())
    if len(plans) != 11 or set(plans) != set(recipes):
        raise ValueError("Freeze plans for all 11 groups before scoring")
    reference = pd.read_csv(RELEASE / "by_seed.csv").query("method == 'selected'").set_index(["group", "seed"])
    cells_out, shifts = [], []
    baseline = CurrentEnsemble()
    for group in load_groups(artifacts):
        shifts.extend(charge_shift(group))
        train_cells = {cell.cell_id for cell in group.train}
        plan = plans[group.name]
        for seed, frame, _ in baseline.test(group):
            heldout = group.roster["per_cell"]
            if train_cells.intersection(heldout):
                raise ValueError("Development and test cells overlap")
            frame = add_cnn(frame, [forecasts / group.name / f"test_{seed}.npz"], [heldout])
            x = release_prediction(frame, recipes[group.name]["selected"])
            predictions = {"baseline": x, "calibrated": correct(x, plan["curve"], plan["share"])}
            for name, estimate in predictions.items():
                scores, detail = summarize(frame.index.get_level_values("cell").to_numpy(),
                                           frame.target.to_numpy(), estimate)
                if name == "baseline":
                    np.testing.assert_allclose([scores["macro_rmse_pp"], scores["macro_mape_pct"]],
                                               reference.loc[(group.name, seed), METRICS], rtol=0, atol=2e-6)
                cells_out.append(detail.assign(group=group.name, seed=seed, model=name))
        print(f"Test {group.name}", flush=True)
    cells = pd.concat(cells_out, ignore_index=True)
    cells.to_csv(out / "test_cells.csv", index=False)
    pd.DataFrame(shifts).to_csv(out / "charge_shift_cells.csv", index=False)
    seed_scores = cells.groupby(["group", "seed", "model"])[METRICS].mean()
    if len(seed_scores) != 11 * 5 * 2:
        raise ValueError("Incomplete test")
    seed_scores.to_csv(out / "test_by_seed.csv")
    group_scores = seed_scores.groupby(["group", "model"]).median().unstack()
    group_scores.columns = [f"test_{name}_{metric}" for metric, name in group_scores.columns]
    val = pd.read_csv(out / "validation.csv")
    by_group = pd.read_csv(PROCESSED_RESULTS / "selections/published_peng.csv").set_index("group")[["model","rmse_pp"]]
    by_group.columns = ["peng_model", "peng_published_rmse_pp"]
    for name, subset in [("baseline", val[val.share == 0]), ("calibrated", val[val.selected])]:
        data = subset.set_index("group")
        by_group = by_group.join(data[METRICS].add_prefix(f"val_{name}_"), validate="one_to_one")
    meta = val[val.selected].set_index("group")[["share", "validation_rows", "validation_cells"]]
    by_group = by_group.join(meta).join(group_scores)
    by_group.to_csv(out / "comparison.csv")
    paired_intervals(cells.rename(columns={"group": "unit"}), models=("calibrated",),
                     reference="baseline").to_csv(out / "paired_intervals.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--forecasts", type=Path, help="Defaults to ARTIFACTS/peng_charge_articles_det/curves")
    parser.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "peng_residual_calibration")
    parser.add_argument("--stage", choices=("all", "select", "score"), default="all")
    args = parser.parse_args()
    artifacts = args.artifacts.resolve()
    forecasts = args.forecasts or artifacts / "peng_charge_articles_det/curves"
    args.output.mkdir(parents=True, exist_ok=True)
    recipes = json.loads((RELEASE / "plans.json").read_bytes())
    with threadpool_limits(limits=2):
        if args.stage in ("all", "select"):
            validate(artifacts, forecasts, args.output, recipes)
        if args.stage in ("all", "score"):
            score(artifacts, forecasts, args.output, recipes)


if __name__ == "__main__":
    main()
