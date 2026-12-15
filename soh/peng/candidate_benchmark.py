"""Validate new Peng candidates against the current blend and score locked plans."""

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
from soh.peng.ensemble import component_count, update_weights
from soh.peng.evaluation import paired_risk
from soh.peng.protocol import locked
from soh.peng.run_data import load_groups, row_index


RELEASE = PROCESSED_RESULTS / "peng_cnn_blend"
METRICS = ["rmse_pp", "mape_pct"]


def forecast(frame, weights, processing):
    features = frame.drop(columns="target")
    return postprocess(mix(features, weights), features, processing)


def scores(frame, pred):
    y = frame.target.to_numpy()
    _, cells = summarize(frame.index.get_level_values("cell").to_numpy(), y, pred)
    return np.asarray(pooled_scores(y, pred)), cells


def candidate_frame(fit_predict, source, query, group, seed, manifest, wanted, records, split):
    fitted = fit_predict(source, query, group.api, seed, manifest, group.nominal, wanted)
    if isinstance(fitted, tuple):
        predictions_by_name, details = fitted
        records.append(dict(group=group.name, split=split, **details))
    else:
        predictions_by_name = fitted
    return pd.DataFrame(predictions_by_name, index=row_index(query))


def select(artifacts, forecasts, out, recipes, fit_predict, names, shares, groups):
    published = pd.read_csv(RELEASE / "by_group_validation.csv").set_index("group")
    plans, table, summary, fits = {}, [], [], []
    for group, frame, _, _ in validation_frames(artifacts, forecasts, CurrentEnsemble()):
        active = names if groups is None or group.name in groups else ()
        if active:
            splits = zip(source_folds(group.train), group.folds, strict=True)
            candidates = [candidate_frame(fit_predict, s, q, group, 0, manifest, active, fits, k)
                          for k, ((s, q), manifest) in enumerate(splits)]
            oof = pd.concat(candidates, verify_integrity=True).loc[frame.index]
            frame = frame.join(oof, validate="one_to_one")
        base = recipes[group.name]["selected"]
        filters = base["postprocessing"]
        baseline, baseline_cells = scores(frame, forecast(frame, base["weights"], filters))
        np.testing.assert_allclose(baseline, published.loc[group.name, ["selected_val_rmse", "selected_val_mape"]],
                                   atol=2e-6, rtol=0)
        grid = [("baseline", 0., base["weights"])]
        grid.extend((name, share, update_weights(base["weights"], name, share))
                    for name in active for share in shares)
        best_risk = 0.
        chosen = dict(name="baseline", share=0., weights=base["weights"], postprocessing=filters)
        for name, share, weights in grid:
            pooled, per_cell = scores(frame, forecast(frame, weights, filters))
            if not per_cell.cell.equals(baseline_cells.cell) or component_count(weights) > 5:
                raise ValueError(f"Different validation cells or excess ensemble size in {group.name}")
            risk = paired_risk(per_cell[METRICS].to_numpy(), baseline_cells[METRICS].to_numpy())
            table.append(dict(group=group.name, candidate=name, share=share, risk=risk,
                              rmse_pp=pooled[0], mape_pct=pooled[1], rows=len(frame), cells=len(per_cell)))
            if risk < best_risk - 1e-10 and (pooled <= baseline).all():
                chosen = dict(name=name, share=share, weights=weights, postprocessing=filters)
                best_risk = risk
        plans[group.name] = chosen
        selected_scores, _ = scores(frame, forecast(frame, chosen["weights"], filters))
        summary.append(dict(group=group.name, val_current_rmse_pp=baseline[0], val_current_mape_pct=baseline[1],
                            val_selected_rmse_pp=selected_scores[0], val_selected_mape_pct=selected_scores[1]))
        print(f"Validation {group.name}: {chosen['name']} {chosen['share']}", flush=True)
    if len(plans) != 11 or set(plans) != set(recipes):
        raise ValueError("Incomplete Peng validation")
    locked(out / "plans.json", plans)
    pd.DataFrame(table).to_csv(out / "validation.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "validation_summary.csv", index=False)
    if fits:
        pd.DataFrame(fits).to_csv(out / "validation_fits.csv", index=False)


def score(artifacts, forecasts, out, recipes, fit_predict):
    plans = json.loads((out / "plans.json").read_bytes())
    if len(plans) != 11 or set(plans) != set(recipes):
        raise ValueError("Freeze plans for all 11 groups before scoring")
    published = pd.read_csv(RELEASE / "by_seed.csv").query("method == 'selected'").set_index(["group", "seed"])
    article = pd.read_csv(PROCESSED_RESULTS / "selections/published_peng.csv").set_index("group")
    validation = pd.read_csv(out / "validation.csv").set_index(["group", "candidate", "share"])
    baseline = CurrentEnsemble()
    all_cells, results, fits = [], [], []
    for group in load_groups(artifacts):
        base, selected = recipes[group.name]["selected"], plans[group.name]
        holdout = read_cells(group.test_paths, group.roster, group.api)
        ctx = json.loads((group.reference / "contexts.json").read_bytes())
        group_scores = []
        for seed, frame, _ in baseline.test(group):
            heldout = group.roster["per_cell"]
            frame = add_cnn(frame, [forecasts / group.name / f"test_{seed}.npz"], [heldout])
            if selected["share"]:
                extra = candidate_frame(fit_predict, group.train, holdout, group, seed, ctx[str(seed)],
                                        [selected["name"]], fits, seed)
                frame = frame.join(extra.loc[frame.index], validate="one_to_one")
            for label, config in (("current", base), ("selected", selected)):
                pred = forecast(frame, config["weights"], config["postprocessing"])
                _, cells = scores(frame, pred)
                metrics = cells[METRICS].mean().to_numpy()
                if label == "current":
                    np.testing.assert_allclose(metrics, published.loc[(group.name, seed), METRICS], atol=2e-6, rtol=0)
                all_cells.append(cells.assign(group=group.name, seed=seed, method=label))
                group_scores.append(dict(method=label, seed=seed, rmse_pp=metrics[0], mape_pct=metrics[1]))
        data = pd.DataFrame(group_scores)
        if len(data) != 10 or len(data.seed.unique()) != 5:
            raise ValueError("Missing test runs")
        data = data.groupby("method")[METRICS].median()
        row = dict(group=group.name, candidate=selected["name"], share=selected["share"], test_cells=len(holdout),
                   test_rows=sum(len(c.rows) for c in holdout), peng_model=article.loc[group.name, "model"],
                   peng_published_rmse_pp=article.loc[group.name, "rmse_pp"])
        for label, name, share in (("current", "baseline", 0.), ("selected", selected["name"], selected["share"])):
            for metric in METRICS:
                row[f"val_{label}_{metric}"] = validation.loc[(group.name, name, share), metric]
                row[f"test_{label}_{metric}"] = data.loc[label, metric]
        results.append(row)
        print(f"Test {group.name}", flush=True)
    pd.concat(all_cells, ignore_index=True).to_csv(out / "test_cells.csv", index=False)
    pd.DataFrame(results).to_csv(out / "comparison.csv", index=False)
    if fits:
        pd.DataFrame(fits).to_csv(out / "test_fits.csv", index=False)


def run(description, folder, fit_predict, names, *, groups=None, shares=(.1, .25, .5, 1.)):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--forecasts", type=Path)
    parser.add_argument("--output", type=Path, default=PROCESSED_RESULTS / folder)
    parser.add_argument("--stage", choices=("all", "select", "score"), default="all")
    args = parser.parse_args()
    root = args.artifacts.resolve()
    forecasts = args.forecasts or root / "peng_charge_articles_det/curves"
    args.output.mkdir(parents=True, exist_ok=True)
    recipes = json.loads((RELEASE / "plans.json").read_bytes())
    with threadpool_limits(limits=2):
        if args.stage in ("select", "all"):
            select(root, forecasts, args.output, recipes, fit_predict, names, shares, groups)
        if args.stage in ("score", "all"):
            score(root, forecasts, args.output, recipes, fit_predict)
