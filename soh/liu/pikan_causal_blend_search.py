"""Choose causal per-cycle SoH blends in integer percent steps on held-out training cells."""

import argparse
import hashlib
from itertools import combinations
import json

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from soh.liu.pikan_mit_confirm import feature_views, held_out_order
from soh.liu.pikan_table71 import aggregate, author_metric_audit, cell_files
from soh.liu.pikan_table71_blends import paper_thresholds, training_rows
from soh.liu.pikan_table71_challengers import estimator
from soh.liu.pikan_table71_filters import apply_filter
from recharge_baseline.pikan_catboost import author_module
from soh.xjtu.xjtu_b1_cellwise_upgrade import poly_ridge
from soh.xjtu.xjtu_b1_gpu_upgrade import predict, train
from soh.constants import (
    B1NetworkConfig as Config,
    CAUSAL_BLEND_SEARCH_CHARGE as CHARGE,
    CAUSAL_BLEND_SEARCH_EPOCHS as EPOCHS,
    CAUSAL_BLEND_SEARCH_GRID as GRID_VALUES,
    CAUSAL_BLEND_SEARCH_MODELS as MODELS,
    CAUSAL_BLEND_SEARCH_OUT as OUT,
    CAUSAL_BLEND_SEARCH_POLICIES as POLICIES,
    CAUSAL_BLEND_SEARCH_SIGNALS as SIGNALS,
    LIU_COHORTS as COHORTS,
    LIU_OUT as TABLE,
    LIU_REPO as REPO,
    TABLE71_BLENDS_NAMES as NAMES,
)


GRID = np.asarray(GRID_VALUES, dtype=int)


def features(signal):
    views = feature_views(signal)
    raw, physical = views["baseline"], views["physical"]
    neural = pd.concat([physical.loc[:, list(CHARGE)], raw.iloc[:, :16].add_prefix("raw_")], axis=1)
    return {
        "CatBoost_raw": raw, "CatBoost_history": views["long_history"], "HistGB_physical": physical,
        "Ridge_charge": physical.loc[:, list(CHARGE)], "PhysicsKAN": neural,
    }


def profiles(paths, nominal, with_targets, *, repo=REPO):
    frames, regions = [], {name: [] for name in MODELS}
    for path in paths:
        cols = [*SIGNALS, "capacity"] if with_targets else list(SIGNALS)
        raw = pd.read_csv(path, usecols=cols).replace([np.inf, -np.inf], np.nan)
        signal = raw.loc[:, SIGNALS]
        frame = pd.DataFrame(dict(cell=path.relative_to(repo / "Data").as_posix(),
                                  cycle=np.arange(len(signal)), observable=signal.notna().any(axis=1)))
        if with_targets:
            frame["target"] = (raw.capacity / nominal).astype(np.float32)
        full = features(signal)
        for cut in {1, max(1, len(signal) // 2), max(1, len(signal) - 1)}:
            prefix = features(signal.iloc[:cut])
            for name in MODELS:
                pd.testing.assert_frame_equal(full[name].iloc[:cut], prefix[name], check_exact=True)
        frames.append(frame)
        for name in MODELS:
            regions[name].append(full[name].to_numpy(dtype=np.float32))
    return pd.concat(frames, ignore_index=True), {name: np.concatenate(matrices) for name, matrices in regions.items()}


def scoreable(frame):
    return (frame.observable & np.isfinite(frame.target) & frame.target.gt(0)).to_numpy()


def learner(name, frame, x, ids, z, kan, device, *, tree_iterations=None):
    if name == "PhysicsKAN":
        take = training_rows(ids, 12000)
        median = pd.DataFrame(x[take]).median().fillna(0).to_numpy(dtype=np.float32)
        fit = np.where(np.isfinite(x), x, median)
        test = np.where(np.isfinite(z), z, median)
        cfg = Config("KAN", "causal_observed", .20)
        model, scale = train(cfg, 42, kan, fit, frame, take, device, epochs=EPOCHS, batch_size=1024)
        return predict(model, scale, test, device).astype(float)
    if name.startswith("CatBoost"):
        model = CatBoostRegressor(iterations=tree_iterations or 400, depth=5 if name.endswith("raw") else 6, learning_rate=.055,
                                  random_seed=42, thread_count=3, verbose=False, allow_writing_files=False)
        limit = 40000
    elif name == "HistGB_physical":
        model, limit = estimator("HistGB").set_params(max_iter=tree_iterations or 240), 40000
    else:
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), poly_ridge(24))
        limit = 25000
    fit_ids = training_rows(ids, limit)
    y = frame.target.to_numpy()
    return model.fit(x[fit_ids], y[fit_ids]).predict(z).astype(float)


def crossfit(frame, views, kan, device):
    valid = scoreable(frame)
    folds = list(GroupKFold(n_splits=3).split(frame, groups=frame.cell))
    forecasts = {name: np.full(len(frame), np.nan) for name in MODELS}
    cell_folds = {}
    for i, (fit, held) in enumerate(folds, start=1):
        a = set(frame.cell.iloc[fit])
        b = set(frame.cell.iloc[held])
        assert a.isdisjoint(b)
        assert a | b == set(frame.cell)
        cell_folds.update(dict.fromkeys(b, i))
        for name, x in views.items():
            forecasts[name][held] = learner(name, frame, x, fit[valid[fit]], x[held], kan, device)
        print(f"  training-cell validation fold {i}/{len(folds)}", flush=True)
    if not all(np.isfinite(values).all() for values in forecasts.values()):
        raise ValueError("Non-finite validation predictions")
    return forecasts, cell_folds


def pair_errors(y, first, second, groups, weights):
    """Macro errors at every weight using squared-error moments and sorted MAPE knots."""
    rmse, mape = [], []
    for ids in groups:
        offset = second[ids] - y[ids]
        delta = first[ids] - second[ids]
        square = np.mean(offset**2) + 2 * weights * np.mean(offset * delta) + weights**2 * np.mean(delta**2)
        rmse.append(np.sqrt(np.maximum(square, 0)) * 100)
        active = delta != 0
        denominator = y[ids]
        fixed = np.sum(np.abs(offset[~active]) / denominator[~active])
        knots = -offset[active] / delta[active]
        slopes = np.abs(delta[active]) / denominator[active]
        order = np.argsort(knots)
        knots, slopes = knots[order], slopes[order]
        slope_sum = np.r_[0., np.cumsum(slopes)]
        knot_sum = np.r_[0., np.cumsum(knots * slopes)]
        pivot = np.searchsorted(knots, weights, side="right")
        error = fixed + weights * (2 * slope_sum[pivot] - slope_sum[-1]) + knot_sum[-1] - 2 * knot_sum[pivot]
        mape.append(100 * np.maximum(error, 0) / len(ids))
    return np.asarray(rmse), np.asarray(mape)


def refine_triples(predictions, pairs, measure):
    """Refine three-model weights by transferring integer percentage points."""
    checked = []
    for members in combinations(predictions, 3):
        edges = pairs.loc[pairs["first"].isin(members) & pairs["second"].isin(members)]
        initial = edges.iloc[0]
        seed = {initial["first"]: initial.first_pct, initial["second"]: initial.second_pct}
        counts = tuple(int(seed.get(name, 0)) for name in members)
        estimates = np.column_stack([predictions[name] for name in members])
        seen = {}

        def examine(weights):
            if weights not in seen:
                forecast = estimates @ (np.asarray(weights) / 100)
                rmse, mape, cost = measure(forecast, np.count_nonzero(weights))
                row = dict(members=dict(zip(members, weights, strict=True)), rmse=rmse, mape=mape, cost=cost)
                seen[weights] = row
                checked.append(row)
            return seen[weights]["cost"]

        for step in (20, 10, 5, 2, 1):
            while True:
                neighbors = [counts]
                for origin in range(3):
                    if counts[origin] < step:
                        continue
                    for destination in range(3):
                        if origin != destination:
                            candidate = list(counts)
                            candidate[origin] -= step
                            candidate[destination] += step
                            neighbors.append(tuple(candidate))
                winner = min(neighbors, key=examine)
                if examine(winner) >= examine(counts) - 1e-12:
                    break
                counts = winner
    return sorted(checked, key=lambda row: (row["cost"], row["rmse"], row["mape"]))


def choose_weights(frame, forecasts, fold_by_cell, refine=False, member_audit=False):
    keep = scoreable(frame)
    eligible = frame.loc[keep].reset_index(drop=True)
    groups = list(eligible.groupby("cell", sort=False).indices.values())
    folds = np.array([fold_by_cell[eligible.cell.iloc[idx[0]]] for idx in groups])
    y = eligible.target.to_numpy(dtype=float)
    options, filtered = [], {}
    for name in forecasts:
        for policy in POLICIES:
            p = apply_filter(frame, forecasts[name], policy)[keep]
            filtered[name, policy] = p
            values = pair_errors(y, p, p, groups, np.array([1.]))
            options.append(dict(model=name, policy=policy, rmse=values[0].mean(), mape=values[1].mean(),
                                fold_scores=np.array([[m[folds == f].mean() for m in values] for f in (1, 2, 3)])))
    minima = np.array([[row["rmse"], row["mape"]] for row in options]).min(axis=0)
    fold_minima = np.stack([row["fold_scores"] for row in options]).min(axis=0)

    def ranking(rmse, mape, active):
        global_loss = np.maximum(rmse.mean(axis=0) / minima[0], mape.mean(axis=0) / minima[1])
        by_fold = np.array([np.maximum(rmse[folds == f].mean(axis=0) / fold_minima[f - 1, 0],
                                      mape[folds == f].mean(axis=0) / fold_minima[f - 1, 1]) for f in (1, 2, 3)])
        return .8 * global_loss + .2 * by_fold.max(axis=0) + .002 * (active - 1)

    selected = {}
    single_trials = []
    for (name, policy), pred in filtered.items():
        r, m = pair_errors(y, pred, pred, groups, np.array([1.]))
        cost = float(ranking(r, m, 1)[0])
        single_trials.append(dict(model=name, policy=policy, rmse=float(r.mean()), mape=float(m.mean()), cost=cost))
        if name not in selected or cost < selected[name][1]:
            selected[name] = (policy, cost)
    test_cases = combinations(forecasts, 2)
    results = []
    for first, second in test_cases:
        a, b = filtered[first, selected[first][0]], filtered[second, selected[second][0]]
        r, m = pair_errors(y, a, b, groups, GRID / 100)
        check_weight = .57
        check = aggregate(eligible, check_weight * a + (1 - check_weight) * b)
        np.testing.assert_allclose([r[:, 57].mean(), m[:, 57].mean()], [check["macro_rmse"], check["macro_mape"]],
                                   atol=1e-9, rtol=0)
        cost = ranking(r, m, 1 + ((GRID > 0) & (GRID < 100)))
        results.extend(dict(first=first, second=second, first_pct=int(w), second_pct=int(100-w),
                            rmse=float(r[:, w].mean()), mape=float(m[:, w].mean()), cost=float(cost[w]))
                       for w in GRID)
    trials = pd.DataFrame(results).sort_values(["cost", "rmse", "mape", "first", "second", "first_pct"])
    single = pd.DataFrame(single_trials).sort_values(["cost", "rmse", "mape", "model", "policy"])

    def as_candidate(row):
        return dict(members={row["first"]: int(row["first_pct"]), row["second"]: int(row["second_pct"])},
                    **{key: row[key] for key in ("rmse", "mape", "cost")})

    pick = as_candidate(trials.iloc[0])
    triples = []
    if refine:
        cell_indices = np.empty(len(y), dtype=int)
        for cell_id, rows in enumerate(groups):
            cell_indices[rows] = cell_id
        n = np.bincount(cell_indices)

        def measure(p, active):
            error = p - y
            r = 100 * np.sqrt(np.bincount(cell_indices, weights=error ** 2) / n)[:, None]
            m = 100 * (np.bincount(cell_indices, weights=np.abs(error) / y) / n)[:, None]
            return float(r.mean()), float(m.mean()), float(ranking(r, m, active)[0])

        pool = {name: filtered[name, value[0]] for name, value in selected.items()}
        triples = refine_triples(pool, trials, measure)
        pick = min(pick, triples[0], key=lambda row: row["cost"])

    def recipe(candidate):
        members = {name: dict(weight=int(w) / 100, filter=selected[name][0])
                   for name, w in candidate["members"].items() if w}
        return dict(members=members, validation={k: float(candidate[k]) for k in ("rmse", "mape", "cost")})

    def member_choice(name, include):
        has_model = (trials["first"].eq(name) & trials.first_pct.gt(0)) | (trials["second"].eq(name) & trials.second_pct.gt(0))
        edge = as_candidate(trials.loc[has_model.eq(include)].iloc[0])
        local = [row for row in triples if bool(row["members"].get(name, 0)) == include]
        return recipe(min([edge, *local], key=lambda row: row["cost"]))

    result = {**recipe(pick), "physics": member_choice("PhysicsKAN", True), "single": single.iloc[0].to_dict()}
    if member_audit:
        result["with_member"] = {name: member_choice(name, True) for name in forecasts}
        result["without_member"] = {name: member_choice(name, False) for name in forecasts}
    return result, trials, single, triples


def select(case, label, kan, device):
    dataset, batch, group, nominal = case
    train_paths, test_paths = cell_files(dataset, batch, group)
    assert set(train_paths).isdisjoint(test_paths)
    frame, views = profiles(train_paths, nominal, with_targets=True)
    print(f"{label}: selecting with {frame.cell.nunique()} training cells", flush=True)
    oof, splits = crossfit(frame, views, kan, device)
    recipe, grid, single, _ = choose_weights(frame, oof, splits)
    folder = OUT / label
    folder.mkdir(parents=True, exist_ok=True)
    grid.to_csv(folder / "validation_weight_grid.csv", index=False)
    single.to_csv(folder / "validation_single_models.csv", index=False)
    frame.assign(fold=frame.cell.map(splits), **oof).to_csv(folder / "validation_predictions.csv", index=False)
    locked = dict(label=label, dataset=dataset, group=group, training_cells=sorted(splits), validation_folds=splits,
                  step=.01, test_labels_read=False, epochs=EPOCHS, **recipe)
    (folder / "locked_recipe.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")
    print(f"{label} locked: {recipe['members']}", flush=True)


def freeze(label):
    folder = OUT / label
    original = json.loads((folder / "locked_recipe.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(folder / "validation_predictions.csv")
    frame["target"] = frame.target.astype(np.float32)
    assert set(frame.cell.unique()) == set(original["training_cells"])
    assert frame.cell.map(original["validation_folds"]).equals(frame.fold)
    recipe, _, _, triples = choose_weights(frame, {name: frame[name].to_numpy() for name in MODELS},
                                           original["validation_folds"], refine=True)
    pd.DataFrame(triples).to_csv(folder / "validation_triple_search.csv", index=False)
    frozen = {**original, **recipe, "search": "Exhaustive 1% pair grid, then integer coordinate refinement of triplets"}
    (folder / "frozen_recipe.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    print(f"{label} frozen: {recipe['members']}", flush=True)


def evaluate(case, label, kan, device):
    dataset, batch, group, nominal = case
    train_paths, test_paths = cell_files(dataset, batch, group)
    folder = OUT / label
    recipe_bytes = (folder / "frozen_recipe.json").read_bytes()
    recipe = json.loads(recipe_bytes)
    fit, x = profiles(train_paths, nominal, with_targets=True)
    test, z = profiles(test_paths, nominal, with_targets=False)
    assert sorted(fit.cell.unique()) == recipe["training_cells"]
    assert set(fit.cell).isdisjoint(test.cell)
    ids = np.flatnonzero(scoreable(fit))
    selected = recipe["members"]
    physics = recipe["physics"]["members"]
    solo = recipe["single"]
    fitted = {name: learner(name, fit, x[name], ids, z[name], kan, device)
              for name in sorted({*selected, *physics, solo["model"]})}
    forecasts = {"validation_best_single": apply_filter(test, fitted[solo["model"]], solo["policy"])}
    for name, parts in (("locked_blend", selected), ("locked_PhysicsKAN_blend", physics)):
        forecasts[name] = sum(info["weight"] * apply_filter(test, fitted[member], info["filter"])
                              for member, info in parts.items())
    for values in forecasts.values():
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite predictions for {label}")
    test.assign(**forecasts).to_csv(folder / "locked_predictions_without_labels.csv", index=False)

    target = np.concatenate([pd.read_csv(path, usecols=["capacity"]).capacity.to_numpy() for path in test_paths])
    test["target"] = (target / nominal).astype(np.float32)
    refs = pd.read_csv(TABLE / "test_predictions.csv")
    paper = pd.read_csv(TABLE / "published_table71.csv")
    workbook = pd.read_csv(TABLE / "published_workbook_check.csv")
    matched = refs.loc[refs.dataset.eq(dataset) & refs.group.eq(group)].reset_index(drop=True)
    idx = held_out_order(test, matched)
    full = scoreable(test)
    scopes = (("full", test.loc[full].reset_index(drop=True), full), ("article_rows", matched, idx))
    rows = []
    bounds = paper_thresholds(dataset, group, paper, workbook)
    for scope, frame, mask in scopes:
        for name, estimate in forecasts.items():
            p = estimate[mask]
            part = aggregate(frame, p)
            audit = author_metric_audit(dataset, frame.target.to_numpy(dtype=np.float32), p) if scope == "article_rows" else {}
            row = dict(label=label, dataset=dataset, group=group, method=name, scope=scope, rows=len(frame),
                       recipe_sha256=hashlib.sha256(recipe_bytes).hexdigest(),
                       cells=frame.cell.nunique(), **bounds, **part, **audit)
            for ref in ("table", "workbook"):
                row[f"both_below_{ref}"] = (audit["author_rmse"] < bounds[f"{ref}_rmse"]
                                            and audit["author_mape"] < bounds[f"{ref}_mape"]) if audit else None
            rows.append(row)
    data = pd.DataFrame(rows)
    data.to_csv(folder / "test_metrics.csv", index=False)
    print(data[["label", "scope", "method", "macro_rmse", "macro_mape", "author_rmse", "author_mape"]]
          .round(5).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "freeze", "evaluate"), required=True)
    parser.add_argument("--groups", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    stage = select if args.stage == "select" else evaluate
    marker = {"select": "locked_recipe.json", "freeze": "frozen_recipe.json", "evaluate": "test_metrics.csv"}[args.stage]
    if args.stage == "evaluate" and not all((OUT / name / "frozen_recipe.json").is_file() for name in NAMES):
        raise FileNotFoundError("Lock recipes for all eleven cohorts before evaluating the public test")
    torch.set_num_threads(2)
    kan = None if args.stage == "freeze" else author_module().KAN
    with threadpool_limits(limits=3):
        for label in args.groups:
            if args.resume and (OUT / label / marker).is_file():
                continue
            if args.stage == "freeze":
                freeze(label)
            else:
                stage(COHORTS[NAMES.index(label)], label, kan, torch.device("cuda"))


if __name__ == "__main__":
    main()
