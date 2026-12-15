"""Test a charge-increment Ridge with finite-memory integration on four Peng groups."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.blend_selection import mix
from soh.constants import PROCESSED_RESULTS
from soh.metrics import pooled_scores, summarize
from soh.peng.charge_reference import CurrentEnsemble, postprocess
from soh.peng.cnn_forecasts import add_cnn, validation_frames
from soh.peng.data import read_cells, source_folds
from soh.peng.ensemble import component_count
from soh.peng.evaluation import paired_risk
from soh.peng.history import segments_for
from soh.peng.increment_observer import GROUPS, HORIZONS, PENALTIES, SHARES, observe, potentials, reserve_slot
from soh.peng.observer_evaluation import METRICS, RELEASE, save_scores, signals
from soh.peng.protocol import locked
from soh.peng.run_data import load_groups, row_index


def correct(anchor, potential, rows, segments, horizon):
    return np.concatenate([observe(anchor[sl], potential[sl], rows[sl], horizon) for sl in segments])


def anchor_prediction(frame, weights, processing):
    features = frame.loc[:, list(weights)]
    return postprocess(mix(features, weights), features, processing)


def validation_potentials(group, index):
    predicted = pd.DataFrame(index=index, columns=PENALTIES, dtype=float)
    for (source, valid), fold in zip(source_folds(group.train), group.folds, strict=True):
        if [c.cell_id for c in source] != fold["source"] or [c.cell_id for c in valid] != fold["valid"]:
            raise ValueError(f"Different source fold for {group.name}")
        values = potentials(source, valid, group, 0, fold)
        for alpha, signal in values.items():
            predicted.loc[row_index(valid), alpha] = signal
    if not np.isfinite(predicted.to_numpy()).all():
        raise ValueError("Missing out-of-fold increments")
    return predicted


def select(group, frame, recipe, current, cells, rows):
    targets = frame.target.to_numpy()
    pooled_base = np.array(pooled_scores(targets, current))
    by_cell = summarize(cells, targets, current)[1][METRICS].to_numpy()
    incumbent = dict(method="current", weights=recipe["weights"])
    best, best_risk = incumbent, 0.
    metrics = [dict(method="current", risk=0., rmse_pp=pooled_base[0], mape_pct=pooled_base[1])]
    if group.name not in GROUPS:
        return best, metrics
    estimate = validation_potentials(group, frame.index)
    weights = reserve_slot(recipe["weights"])
    anchor = anchor_prediction(frame, weights, recipe["postprocessing"])
    pruned = pooled_scores(targets, anchor)
    metrics.append(dict(method="pruned_anchor", rmse_pp=pruned[0], mape_pct=pruned[1]))
    segments = segments_for(cells, rows)
    for alpha in PENALTIES:
        for horizon in HORIZONS:
            drift = correct(anchor, estimate[alpha].to_numpy(), rows, segments, horizon) - anchor
            for share in SHARES:
                pred = anchor + share * drift
                pooled = np.asarray(pooled_scores(targets, pred))
                detail = summarize(cells, targets, pred)[1][METRICS].to_numpy()
                risk = paired_risk(detail, by_cell)
                config = dict(method="increment_ridge", penalty=alpha, horizon=horizon, share=share)
                metrics.append(dict(**config, risk=risk, rmse_pp=pooled[0], mape_pct=pooled[1]))
                if risk < best_risk - 1e-10 and (pooled < pooled_base).all():
                    best, best_risk = dict(**config, weights=weights), risk
    return best, metrics


def validate(artifacts, forecasts, out, recipes):
    plans, audit, summary = {}, [], []
    reference = pd.read_csv(RELEASE / "by_group_validation.csv").set_index("group")
    for group, frame, _, _ in validation_frames(artifacts, forecasts, CurrentEnsemble()):
        recipe = recipes[group.name]["selected"]
        current, _, _, cells, rows = signals(frame, recipe)
        plan, metrics = select(group, frame, recipe, current, cells, rows)
        baseline = metrics[0]
        np.testing.assert_allclose([baseline[m] for m in METRICS],
                                   reference.loc[group.name, ["selected_val_rmse", "selected_val_mape"]],
                                   atol=2e-6, rtol=0)
        chosen = next(candidate for candidate in metrics
                      if all(candidate.get(k) == v for k,v in plan.items() if k != "weights"))
        row = dict(group=group.name, method=plan["method"])
        row.update({f"val_current_{m}": baseline[m] for m in METRICS})
        row.update({f"val_selected_{m}": chosen[m] for m in METRICS})
        summary.append(row)
        plans[group.name] = plan
        audit.extend(dict(group=group.name, selected=c is chosen, **c) for c in metrics)
        print("Validation", group.name, plan["method"], flush=True)
    if len(plans) != 11 or set(plans) != set(recipes):
        raise ValueError("Missing validation plan")
    locked(out / "plans.json", plans)
    pd.DataFrame(audit).to_csv(out / "validation.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "validation_summary.csv", index=False)


def score(artifacts, forecasts, out, recipes):
    plans = json.loads((out / "plans.json").read_bytes())
    if set(plans) != set(recipes) or len(plans) != 11:
        raise ValueError("Freeze plans for all groups before scoring")
    reference = pd.read_csv(RELEASE / "by_seed.csv").query("method == 'selected'").set_index(["group", "seed"])
    baseline, details = CurrentEnsemble(), []
    for group in load_groups(artifacts):
        plan = plans[group.name]
        recipe = recipes[group.name]["selected"]
        holdout = group.roster["per_cell"]
        if {c.cell_id for c in group.train} & set(holdout):
            raise ValueError("Development and test batteries overlap")
        for seed, frame, _ in baseline.test(group):
            frame = add_cnn(frame, [forecasts / group.name / f"test_{seed}.npz"], [holdout])
            current, _, _, cells, rows = signals(frame, recipe)
            pred = current
            if plan["method"] == "increment_ridge":
                query = read_cells(group.test_paths, group.roster, group.api)
                if not row_index(query).equals(frame.index) or component_count(plan["weights"]) + 1 > 5:
                    raise ValueError("Invalid forecast context or component count")
                context = json.loads((group.reference / "contexts.json").read_bytes())[str(seed)]
                alpha = plan["penalty"]
                signal = potentials(group.train, query, group, seed, context, (alpha,))[alpha]
                anchor = anchor_prediction(frame, plan["weights"], recipe["postprocessing"])
                integration = correct(anchor, signal, rows, segments_for(cells, rows), plan["horizon"])
                pred = anchor + plan["share"] * (integration - anchor)
            for key, values in (("current", current), ("selected", pred)):
                macro, errors = summarize(cells, frame.target.to_numpy(), values)
                if key == "current":
                    np.testing.assert_allclose([macro["macro_rmse_pp"],macro["macro_mape_pct"]],
                                               reference.loc[(group.name, seed), METRICS], atol=2e-6, rtol=0)
                details.append(errors.assign(group=group.name, seed=seed, model=key))
        print("Test", group.name, flush=True)
    save_scores(details, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "peng_increment_observer")
    parser.add_argument("--forecasts", type=Path)
    parser.add_argument("--stage", choices=("all", "select", "score"), default="all")
    args = parser.parse_args()
    artifacts = args.artifacts.resolve()
    forecasts = args.forecasts or artifacts / "peng_charge_articles_det/curves"
    args.output.mkdir(parents=True, exist_ok=True)
    recipes = json.loads((RELEASE / "plans.json").read_bytes())
    with threadpool_limits(limits=2):
        if args.stage in ("select", "all"):
            validate(artifacts, forecasts, args.output, recipes)
        if args.stage in ("score", "all"):
            score(artifacts, forecasts, args.output, recipes)


if __name__ == "__main__":
    main()
