"""Select health-dependent expert weights on development cells and replay five Peng seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.constants import PROCESSED_RESULTS
from soh.metrics import summarize
from soh.peng.charge_reference import CurrentEnsemble
from soh.peng.cnn_forecasts import add_cnn, validation_frames
from soh.peng.conditional_blend import METRICS, apply, forecasts, select
from soh.peng.protocol import locked
from soh.peng.run_data import load_groups


RELEASE = PROCESSED_RESULTS / "peng_cnn_blend"


def validate(artifacts, curves, out, recipes):
    published = pd.read_csv(RELEASE / "by_group_validation.csv").set_index("group")
    plans, rows = {}, []
    for group, frame, _, _ in validation_frames(artifacts, curves, CurrentEnsemble()):
        best, options = select(frame, recipes[group.name]["selected"])
        plans[group.name] = best
        control = options[0]
        np.testing.assert_allclose([control[k] for k in METRICS],
            published.loc[group.name, ["selected_val_rmse", "selected_val_mape"]], rtol=0, atol=2e-6)
        for option in options:
            selected = all(option[k] == v for k, v in best.items())
            rows.append(dict(group=group.name, selected=selected, **option))
        print(f"{group.name}: {best}", flush=True)
    if set(plans) != set(recipes) or len(plans) != 11:
        raise ValueError("Incomplete development cohorts")
    locked(out / "plans.json", plans)
    table = pd.DataFrame(rows)
    table.to_csv(out / "validation.csv", index=False)
    control = table.loc[table.share == 0].set_index("group")[METRICS].add_prefix("val_current_")
    selected = table.loc[table.selected].set_index("group")[METRICS].add_prefix("val_selected_")
    control.join(selected, validate="one_to_one").to_csv(out / "validation_summary.csv")


def score(artifacts, curves, out, recipes):
    plans = json.loads((out / "plans.json").read_bytes())
    if set(plans) != set(recipes) or len(plans) != 11:
        raise ValueError("Expected 11 frozen plans")
    reference = pd.read_csv(RELEASE / "by_seed.csv").query("method == 'selected'").set_index(["group", "seed"])
    records = []
    baseline = CurrentEnsemble()
    for group in load_groups(artifacts):
        roster = group.roster["per_cell"]
        if set(roster) & {c.cell_id for c in group.train}:
            raise ValueError("Test cells in development cohort")
        for seed, frame, _ in baseline.test(group):
            frame = add_cnn(frame, [curves / group.name / f"test_{seed}.npz"], [roster])
            current, experts = forecasts(frame, recipes[group.name]["selected"])
            updated = apply(current, experts, plans[group.name])
            for name, result in (("current", current), ("selected", updated)):
                stats, detail = summarize(frame.index.get_level_values("cell"), frame.target, result)
                if name == "current":
                    np.testing.assert_allclose([stats["macro_" + k] for k in METRICS],
                        reference.loc[(group.name, seed), METRICS], rtol=0, atol=2e-6)
                records.append(detail.assign(group=group.name, seed=seed, model=name))
    table = pd.concat(records, ignore_index=True)
    table.to_csv(out / "test_cells.csv", index=False)
    seeds = table.groupby(["group", "seed", "model"])[METRICS].mean()
    if len(seeds) != 11 * 5 * 2:
        raise ValueError("Incomplete test seeds")
    seeds.to_csv(out / "test_by_seed.csv")
    seeds.groupby(["group", "model"]).median().to_csv(out / "test_summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--curves", type=Path)
    parser.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "peng_conditional_blend")
    parser.add_argument("--stage", choices=("all", "select", "score"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    artifacts = args.artifacts.resolve()
    curves = args.curves or artifacts / "peng_charge_articles_det/curves"
    plans = json.loads((RELEASE / "plans.json").read_bytes())
    with threadpool_limits(limits=2):
        if args.stage in ("select", "all"):
            validate(artifacts, curves, args.output, plans)
        if args.stage in ("score", "all"):
            score(artifacts, curves, args.output, plans)


if __name__ == "__main__":
    main()
