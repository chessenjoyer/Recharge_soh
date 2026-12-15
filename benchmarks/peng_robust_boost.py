"""Fit additive charge-response models and freeze blend weights on Peng validation cells."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.blend_selection import mix
from soh.constants import MAX_ENSEMBLE_MODELS, PROCESSED_RESULTS
from soh.metrics import pooled_scores, summarize
from soh.peng.charge_reference import CurrentEnsemble, postprocess
from soh.peng.cnn_forecasts import add_cnn, validation_frames
from soh.peng.data import build_features, cell_rows, read_cells, source_bounds, source_folds, targets, training_context
from soh.peng.ensemble import component_count, update_weights
from soh.peng.evaluation import paired_risk
from soh.peng.protocol import locked
from soh.peng import cell_mixup, robust_boost, within_cell
from soh.peng.run_data import load_groups, row_index


RELEASE = PROCESSED_RESULTS / "peng_cnn_blend"
METRICS = ["rmse_pp", "mape_pct"]
SHARES = (0.05, 0.15, 0.35, 0.65, 1.0)
FAMILIES = {"shape": (robust_boost.PENALTIES, robust_boost.fit_predict),
            "within": (within_cell.MODES, within_cell.fit_predict),
            "mixup": (cell_mixup.MODES, cell_mixup.fit_predict)}


def predict_context(source, query, group, seed, manifest, fit, models):
    source_ids, _ = cell_rows(source)
    if set(source_ids).intersection(c.cell_id for c in query):
        raise ValueError("Source and query batteries overlap")
    y = targets(source, group.nominal)
    context, _ = training_context(group.api, y, seed, manifest)
    bounds = source_bounds(source)
    x, q = [build_features(cells, *bounds, ("history",), group.api)["history"]
            for cells in (source, query)]
    return fit(x[context], y[context], source_ids[context], q, models)


def forecast(frame, weights, processing):
    features = frame.drop(columns="target")
    return postprocess(mix(features, weights), features, processing)


def validation_grid(group, frame, recipe, models, predict):
    folds = zip(source_folds(group.train), group.folds, strict=True) if models else ()
    for (source, query), manifest in folds:
        if [c.cell_id for c in source] != manifest["source"] or [c.cell_id for c in query] != manifest["valid"]:
            raise ValueError(f"Different validation cells for {group.name}")
        values = predict_context(source, query, group, 0, manifest, predict, models)
        for name, result in values.items():
            frame.loc[row_index(query), name] = result
    rows = []
    cells = frame.index.get_level_values("cell").to_numpy()
    truth = frame.target.to_numpy()
    options = [("baseline", 0., recipe["weights"])]
    options += [(name, share, update_weights(recipe["weights"], name, share))
                for name in models for share in SHARES]
    best_risk, best_plan = 0., None
    for name, share, weights in options:
        if component_count(weights) > MAX_ENSEMBLE_MODELS:
            raise ValueError("Too many estimators")
        prediction = forecast(frame, weights, recipe["postprocessing"])
        errors = summarize(cells, truth, prediction)[1][METRICS].to_numpy()
        pooled = np.asarray(pooled_scores(truth, prediction))
        if name == "baseline":
            reference, control = errors, pooled
        risk = paired_risk(errors, reference)
        plan = dict(name=name, share=share, weights=weights, postprocessing=recipe["postprocessing"])
        if best_plan is None or (risk < best_risk - 1e-10 and np.all(pooled < control)):
            best_plan, best_risk = plan, risk
        rows.append(dict(group=group.name, model=name, share=share, rmse_pp=pooled[0], mape_pct=pooled[1],
                         paired_risk=risk, validation_cells=len(reference), validation_rows=len(cells)))
    for row in rows:
        row["selected"] = row["model"] == best_plan["name"] and row["share"] == best_plan["share"]
    return best_plan, rows


def select(root, forecasts, out, recipes, models, predict, *, groups=None):
    published = pd.read_csv(RELEASE / "by_group_validation.csv").set_index("group")
    plans, rows = {}, []
    for group, frame, _, _ in validation_frames(root, forecasts, CurrentEnsemble()):
        candidates_here = models if groups is None or group.name in groups else {}
        plans[group.name], candidates = validation_grid(group, frame, recipes[group.name]["selected"],
                                                       candidates_here, predict)
        base = candidates[0]
        np.testing.assert_allclose([base[k] for k in METRICS], published.loc[group.name, [
            "selected_val_rmse", "selected_val_mape"]].astype(float), atol=2e-6, rtol=0)
        rows.extend(candidates)
        print(f"Validation {group.name}: {plans[group.name]['name']}, {plans[group.name]['share']}", flush=True)
    if set(plans) != set(recipes) or len(plans) != 11:
        raise ValueError("Expected validation decisions for all 11 groups")
    locked(out / "plans.json", plans)
    validation = pd.DataFrame(rows)
    validation.to_csv(out / "validation.csv", index=False)
    current = validation[validation.model == "baseline"].set_index("group")[METRICS]
    chosen = validation[validation.selected].set_index("group")[METRICS]
    current.add_prefix("val_current_").join(chosen.add_prefix("val_selected_"),
                                          validate="one_to_one").to_csv(out / "validation_summary.csv")


def score(root, forecasts, out, recipes, models, predict):
    plans = json.loads((out / "plans.json").read_bytes())
    if (set(plans) != set(recipes) or len(plans) != 11
            or any(p["name"] != "baseline" and p["name"] not in models for p in plans.values())):
        raise ValueError("Incomplete locked validation plan")
    anchor = CurrentEnsemble()
    published = pd.read_csv(RELEASE / "by_seed.csv").query("method == 'selected'").set_index(["group", "seed"])
    details = []
    for group in load_groups(root):
        plan, old = plans[group.name], recipes[group.name]["selected"]
        query = read_cells(group.test_paths, group.roster, group.api)
        key = row_index(query)
        contexts = json.loads((group.reference / "contexts.json").read_bytes())
        for seed, frame, _ in anchor.test(group):
            frame = add_cnn(frame, [forecasts / group.name / f"test_{seed}.npz"], [group.roster["per_cell"]])
            if not key.equals(frame.index):
                raise ValueError("Different query cycles")
            if plan["name"] != "baseline":
                values = predict_context(group.train, query, group, seed, contexts[str(seed)], predict,
                                         {plan["name"]: models[plan["name"]]})
                frame[plan["name"]] = values[plan["name"]]
            for name, setting in (("baseline", old), ("selected", plan)):
                y = forecast(frame, setting["weights"], setting["postprocessing"])
                summary, per_cell = summarize(key.get_level_values("cell"), frame.target.to_numpy(), y)
                if name == "baseline":
                    np.testing.assert_allclose([summary["macro_" + k] for k in METRICS],
                                               published.loc[(group.name, seed), METRICS], atol=2e-6, rtol=0)
                details.append(per_cell.assign(group=group.name, seed=seed, model=name))
        print(f"Test {group.name}", flush=True)
    cells = pd.concat(details, ignore_index=True)
    cells.to_csv(out / "test_cells.csv", index=False)
    seeds = cells.groupby(["group", "model", "seed"])[METRICS].mean()
    if len(seeds) != 110:
        raise ValueError("Incomplete five-seed comparison")
    seeds.to_csv(out / "test_by_seed.csv")
    test = seeds.groupby(["group", "model"]).median()
    table = pd.read_csv(PROCESSED_RESULTS / "selections/published_peng.csv").set_index("group")[["model", "rmse_pp"]]
    table.columns = ["peng_model", "peng_published_rmse_pp"]
    val = pd.read_csv(out / "validation.csv")
    for role, part in (("baseline", val[val.model == "baseline"]), ("selected", val[val.selected])):
        valid = part.set_index("group")[METRICS]
        table = table.join(valid.add_prefix(f"val_{role}_")).join(
            test.xs(role, level="model").add_prefix(f"test_{role}_"))
    table.join(val[val.selected].set_index("group")[["model", "share"]]).to_csv(out / "comparison.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--forecasts", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--family", choices=FAMILIES, default="shape")
    parser.add_argument("--stage", choices=("all", "select", "score"), default="all")
    args = parser.parse_args()
    root = args.artifacts.resolve()
    if args.output is None:
        folder = {"shape": "peng_robust_boost", "within": "peng_within_cell", "mixup": "peng_cell_mixup"}
        args.output = PROCESSED_RESULTS / folder[args.family]
    forecasts = args.forecasts or root / "peng_charge_articles_det/curves"
    args.output.mkdir(parents=True, exist_ok=True)
    recipes = json.loads((RELEASE / "plans.json").read_bytes())
    with threadpool_limits(limits=2):
        if args.stage in ("select", "all"):
            select(root, forecasts, args.output, recipes, *FAMILIES[args.family],
                   groups=cell_mixup.GROUPS if args.family == "mixup" else None)
        if args.stage in ("score", "all"):
            score(root, forecasts, args.output, recipes, *FAMILIES[args.family])


if __name__ == "__main__":
    main()
