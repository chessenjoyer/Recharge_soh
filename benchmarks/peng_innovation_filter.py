"""Fit and score the causal trend/disagreement filter against the released Peng ensemble."""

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
from soh.peng.innovation_filter import IDENTITY, METRICS, apply, select
from soh.peng.observer_evaluation import RELEASE, save_scores, signals
from soh.peng.protocol import locked
from soh.peng.run_data import load_groups


def validate(artifacts, forecasts, out, recipes):
    reference = pd.read_csv(RELEASE / "by_group_validation.csv").set_index("group")
    plans, results = {}, []
    for group, frame, _, _ in validation_frames(artifacts, forecasts, CurrentEnsemble()):
        args = signals(frame, recipes[group.name]["selected"])
        if set(args[-2]) != {cell.cell_id for cell in group.train}:
            raise ValueError("Validation roster differs from development batteries")
        for fold in group.folds:
            if set(fold["source"]) & set(fold["valid"]):
                raise ValueError("Validation battery in fitting set")
        plan, candidates = select(*args, frame.target.to_numpy())
        np.testing.assert_allclose([candidates[0][m] for m in METRICS],
                                   reference.loc[group.name, ["selected_val_rmse", "selected_val_mape"]],
                                   atol=2e-6, rtol=0)
        plans[group.name] = plan
        results.extend(dict(group=group.name, selected=all(c[k] == v for k,v in plan.items()), **c)
                       for c in candidates)
        print("Validation", group.name, plan, flush=True)
    if len(plans) != 11 or set(plans) != set(recipes):
        raise ValueError("All 11 validation plans are required")
    locked(out / "plans.json", plans)
    table = pd.DataFrame(results)
    table.to_csv(out / "validation.csv", index=False)
    base = table[table.block == 0].set_index("group")[METRICS].add_prefix("val_current_")
    selected = table[table.selected].set_index("group")
    base.join(selected[METRICS].add_prefix("val_selected_")).join(
        selected[["block","gate","strength"]]).to_csv(out / "validation_summary.csv")


def score(artifacts, forecasts, out, recipes):
    plans = json.loads((out / "plans.json").read_bytes())
    if set(plans) != set(recipes) or len(plans) != 11:
        raise ValueError("Freeze plans for all groups before scoring")
    expected = pd.read_csv(RELEASE / "by_seed.csv").query("method == 'selected'").set_index(["group", "seed"])
    details = []
    baseline = CurrentEnsemble()
    for group in load_groups(artifacts):
        test = group.roster["per_cell"]
        if {c.cell_id for c in group.train} & set(test):
            raise ValueError("Development and test batteries overlap")
        for seed, frame, _ in baseline.test(group):
            frame = add_cnn(frame, [forecasts / group.name / f"test_{seed}.npz"], [test])
            args = signals(frame, recipes[group.name]["selected"])
            for name, plan in (("current", IDENTITY), ("selected", plans[group.name])):
                p = apply(*args, plan)
                macro, cells = summarize(args[-2], frame.target.to_numpy(), p)
                if name == "current":
                    np.testing.assert_allclose([macro["macro_rmse_pp"],macro["macro_mape_pct"]],
                                               expected.loc[(group.name, seed), METRICS], atol=2e-6, rtol=0)
                details.append(cells.assign(group=group.name, seed=seed, model=name))
        print("Test", group.name, flush=True)
    save_scores(details, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--forecasts", type=Path)
    parser.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "peng_innovation_filter")
    parser.add_argument("--stage", choices=("all","select","score"), default="all")
    args = parser.parse_args()
    root = args.artifacts.resolve()
    forecasts = args.forecasts or root / "peng_charge_articles_det/curves"
    recipes = json.loads((RELEASE / "plans.json").read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        if args.stage in ("select", "all"):
            validate(root, forecasts, args.output, recipes)
        if args.stage in ("score", "all"):
            score(root, forecasts, args.output, recipes)


if __name__ == "__main__":
    main()
