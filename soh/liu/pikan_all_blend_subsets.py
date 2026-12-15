"""Evaluate all non-empty model subsets with 1% weights and cell-disjoint selection."""

import argparse
import hashlib
from itertools import combinations
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
from threadpoolctl import threadpool_limits

from soh.liu.pikan_causal_blend_search import learner, profiles, scoreable
from soh.liu.pikan_mit_confirm import held_out_order
from soh.liu.pikan_table71 import aggregate, author_metric_audit, cell_files
from soh.liu.pikan_table71_blends import paper_thresholds
from soh.liu.pikan_table71_filters import apply_filter
from recharge_baseline.pikan_catboost import author_module
from soh.xjtu.xjtu_rw_filter_blend_audit import predict_filters, result_folder
from soh.constants import (
    ALL_BLEND_SUBSETS_CANDIDATES as CANDIDATES,
    CAUSAL_BLEND_SEARCH_MODELS as MODELS,
    CAUSAL_BLEND_SEARCH_POLICIES as POLICIES,
    LIU_AUTHOR_JUMPS as AUTHOR_JUMPS,
    LIU_COHORTS as COHORTS,
    LIU_OUT as TABLE,
    LIU_REPO as REPO,
    TABLE71_BLENDS_NAMES as NAMES,
    XJTU_RW_FILTER_BLEND_AUDIT_OUT as OUT,
)


class Validation:
    def __init__(self, frame, fold, predictions):
        self.y = frame.target.to_numpy(dtype=float)
        self.error = np.column_stack(list(predictions.values())).astype(float, order="C") - self.y[:, None]
        self.groups = list(frame.groupby("cell", sort=False).indices.values())
        eye = np.eye(self.error.shape[1])
        folds = np.array([fold[frame.cell.iloc[ids[0]]] for ids in self.groups])
        buckets = np.vstack([np.ones(len(folds)), *(folds == i for i in (1, 2, 3))]).astype(float)
        self.by_group = buckets / buckets.sum(axis=1, keepdims=True)
        self.by_row = np.empty((len(frame), 4))
        self.moments = []
        for col, ids in enumerate(self.groups):
            x = self.error[ids]
            self.moments.append((x.T @ x) / len(ids))
            self.by_row[ids] = self.by_group[:, col] / (len(ids) * self.y[ids, None])
        self.moments = np.stack(self.moments)
        self.rmse_scale, self.mape_scale = [x.min(axis=1) for x in self.errors(eye)]

    def errors(self, weight):
        variance = np.einsum("ik,gij,jk->gk", weight, self.moments, weight, optimize=True)
        rmse = 100 * (self.by_group @ np.sqrt(np.maximum(variance, 0)))
        mape = 100 * (self.by_row.T @ np.abs(self.error @ weight))
        return rmse, mape

    def costs(self, weight, count):
        r, m = self.errors(weight)
        ratio = np.maximum(r / self.rmse_scale[:, None], m / self.mape_scale[:, None])
        cost = .8 * ratio[0] + .2 * ratio[1:].max(axis=0) + .002 * (count - 1)
        return cost, r[0], m[0], ratio[1:].max(axis=0)

    def continuous(self, indices, start):
        k = len(indices)
        error = np.ascontiguousarray(self.error[:, indices])
        moment = self.moments[:, indices][:, :, indices]
        scales = np.column_stack([self.rmse_scale, self.mape_scale]).ravel()
        cache_w, cache = None, None

        def metrics(w):
            nonlocal cache_w, cache
            if cache_w is not None and np.array_equal(cache_w, w):
                return cache
            mw = moment @ w
            norm = np.sqrt(np.maximum(mw @ w, 1e-20))
            residual = error @ w
            absolute = np.sqrt(residual**2 + 1e-12)
            rmse = 100 * (self.by_group @ norm)
            mape = 100 * (self.by_row.T @ absolute)
            grad_r = 100 * (self.by_group @ (mw / norm[:, None]))
            grad_m = 100 * (self.by_row.T @ (error * (residual / absolute)[:, None]))
            rates = np.column_stack([rmse, mape]).ravel() / scales
            grad = np.stack([grad_r, grad_m], axis=1).reshape(8, k) / scales[:, None]
            cache_w, cache = w.copy(), (rates, grad)
            return cache

        target = np.r_[np.zeros(k), .8, .2]
        equality = np.r_[np.ones(k), 0., 0.]
        epigraph = np.zeros((8, 2))
        epigraph[:2, 0] = 1
        epigraph[2:, 1] = 1
        initial_rates, _ = metrics(start)
        initial = np.r_[start, initial_rates[:2].max(), initial_rates[2:].max()]
        result = minimize(lambda v: target @ v, initial, jac=lambda _: target, method="SLSQP",
                          bounds=[(.01, 1.)] * k + [(0., None), (0., None)],
                          constraints=[{"type": "eq", "fun": lambda v: equality @ v - 1, "jac": lambda _: equality},
                                       {"type": "ineq", "fun": lambda v: epigraph @ v[k:] - metrics(v[:k])[0],
                                        "jac": lambda v: np.column_stack([-metrics(v[:k])[1], epigraph])}],
                          options={"maxiter": 30, "ftol": 2e-8})
        return result.x[:k], bool(result.success)


def round_simplex(values):
    positive = np.maximum(values * 100 - 1, 0)
    positive *= (100 - len(values)) / positive.sum()
    floor = np.floor(positive).astype(int)
    largest = np.argsort(floor - positive, kind="stable")[:100 - len(values) - floor.sum()]
    floor[largest] += 1
    return floor + 1


def search(val, names=CANDIDATES, min_models=1, max_models=None, required_model=None):
    resolved = {}
    n = len(names)
    upper = n if max_models is None else max_models
    if not 1 <= min_models <= upper <= n:
        raise ValueError("Invalid ensemble size limits")
    required_names = (required_model,) if isinstance(required_model, str) else (required_model or ())
    required = {names.index(name) for name in required_names}
    for count in range(min_models, upper + 1):
        for idx in combinations(range(n), count):
            if required and required.isdisjoint(idx):
                continue
            success = None
            if count == 1:
                candidates = np.array([[100]])
            elif count == 2:
                left = np.arange(1, 100)
                candidates = np.column_stack([left, 100-left])
            else:
                uniform = round_simplex(np.ones(count) / count)
                start = uniform
                if count > min_models:
                    parents = [key for key in combinations(idx, count - 1) if key in resolved]
                    parent = min(parents, key=lambda key: resolved[key]["validation_cost"])
                    start = np.array([resolved[parent]["weights_pct"].get(names[i], 1) for i in idx])
                    start[np.argmax(start)] -= 1
                continuous, success = val.continuous(list(idx), start / 100)
                candidates = np.stack([start, round_simplex(continuous) if np.isfinite(continuous).all() else start,
                                       uniform])

            def score(steps):
                values = []
                for sub in np.array_split(steps, max(1, (len(steps) + 15) // 16)):
                    w = np.zeros((n, len(sub)))
                    w[list(idx)] = sub.T / 100
                    values.append(np.stack(val.costs(w, count), axis=1))
                return np.concatenate(values)

            stats = score(candidates)
            best = int(np.argmin(stats[:, 0]))
            chosen, values = candidates[best], stats[best]
            if count >= 3:
                directions = np.eye(count, dtype=int)
                neighbors = np.array([directions[i] - directions[j] for i in range(count) for j in range(count) if i != j])
                for step in (2, 1):
                    while True:
                        nearby = chosen + step * neighbors
                        nearby = nearby[(nearby >= 1).all(axis=1)]
                        if not len(nearby):
                            break
                        measures = score(nearby)
                        best = int(np.argmin(measures[:, 0]))
                        if measures[best, 0] >= values[0] - 1e-11:
                            break
                        chosen, values = nearby[best], measures[best]
            assert (chosen >= 1).all() and chosen.sum() == 100
            weights = {names[i]: int(w) for i, w in zip(idx, chosen, strict=True)}
            resolved[idx] = dict(model_set=" + ".join(weights), model_count=count, weights_pct=weights,
                                 validation_cost=float(values[0]), validation_rmse=float(values[1]),
                                 validation_mape=float(values[2]), worst_fold_ratio=float(values[3]),
                                 continuous_converged=success)
        print(f"  searched all {count}-model subsets", flush=True)
    return list(resolved.values())


def lock(label):
    source = result_folder(label)
    prior = json.loads((source / "frozen_recipes.json").read_text(encoding="utf-8"))
    full = pd.read_csv(source / "validation_predictions.csv")
    assert set(prior["training_cells"]) == set(full.cell)
    assert full.cell.map(prior["folds"]).equals(full.fold)
    rows = scoreable(full)
    eligible = full.loc[rows].reset_index(drop=True)
    scored = pd.read_csv(source / "validation_single_models.csv")
    filters = {name: str(scored.loc[scored.model.eq(name)].iloc[0].policy) for name in CANDIDATES}
    assert set(filters.values()).issubset(POLICIES)
    forecasts = {name: apply_filter(full, full[name].to_numpy(), filters[name])[rows] for name in CANDIDATES}
    validation = Validation(eligible, prior["folds"], forecasts)
    r, m = validation.errors(np.eye(len(CANDIDATES)))
    for i, (name, p) in enumerate(forecasts.items()):
        check = aggregate(eligible, p)
        np.testing.assert_allclose([r[0, i], m[0, i]], [check["macro_rmse"], check["macro_mape"]], rtol=0, atol=1e-7)
    result = search(validation)
    result.sort(key=lambda row: (row["validation_cost"], row["validation_rmse"], row["model_set"]))
    assert len(result) == 2 ** len(CANDIDATES) - 1
    os_folder = OUT / label
    os_folder.mkdir(parents=True, exist_ok=True)
    locked = dict(label=label, filters=filters, formation=prior.get("filter_training", {}), weight_step=.01,
                  candidate_count=len(CANDIDATES), subset_count=len(result), test_labels_read=False, subsets=result)
    (os_folder / "all_subsets_locked.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")
    print(f"{label} locked >>> {result[0]}", flush=True)


def verify_locks(manifest):
    assert tuple(manifest["cohorts"]) == NAMES
    for label, expected in manifest["cohorts"].items():
        payload = (OUT / label / "all_subsets_locked.json").read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Frozen recipe changed for {label}")


def seal():
    files = {}
    tables = []
    for label in NAMES:
        payload = (OUT / label / "all_subsets_locked.json").read_bytes()
        files[label] = hashlib.sha256(payload).hexdigest()
        frame = pd.DataFrame(json.loads(payload)["subsets"])
        assert len(frame) == frame.model_set.nunique() == 255
        tables.append(frame.assign(label=label, regret=frame.validation_cost / frame.validation_cost.min()))
    data = pd.concat(tables, ignore_index=True)
    shared = data.groupby(["model_set", "model_count"]).regret.agg(mean_ratio="mean", worst_ratio="max").reset_index()
    shared["validation_cost"] = .8 * shared.mean_ratio + .2 * shared.worst_ratio
    shared = shared.sort_values(["validation_cost", "model_count", "model_set"])
    shared.to_csv(OUT / "global_validation_ranking.csv", index=False)
    winner = shared.iloc[0].to_dict()
    locked = dict(cohorts=files, shared_components=winner,
                  selection="Common model set by 80% mean and 20% worst validation-score ratio across cohorts. Per-cohort weights remain distinct.")
    (OUT / "global_lock.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")
    print(f"Shared model set frozen: {winner}", flush=True)


def score_matrix(dataset, full, forecasts, historical):
    y = full.target.to_numpy(dtype=float)
    if historical:
        boundaries = np.r_[np.flatnonzero(np.diff(full.target.to_numpy(dtype=np.float32)) > AUTHOR_JUMPS[dataset]), len(full)]
        starts = np.r_[0, boundaries[:-1] + 1]
        if (boundaries <= starts).any():
            raise ValueError(f"Empty published evaluation segment for {dataset}")
        groups = [slice(a, b) for a, b in zip(starts, boundaries, strict=True)]
    else:
        groups = list(full.groupby("cell", sort=False).indices.values())
    rows = []
    for ids in groups:
        pred = forecasts[ids]
        truth = y[ids, None]
        error = pred - truth
        rows.append(np.stack([100 * np.sqrt(np.mean(error ** 2, axis=0)),
                              100 * np.mean(np.abs(error / (pred if historical else truth)), axis=0)]))
    return np.mean(rows, axis=0)


def evaluate(label, device, kan):
    dataset, batch, group, nominal = COHORTS[NAMES.index(label)]
    train_paths, test_paths = cell_files(dataset, batch, group)
    folder = OUT / label
    payload = (folder / "all_subsets_locked.json").read_bytes()
    locked = json.loads(payload)
    controls = json.loads((result_folder(label) / "frozen_recipes.json").read_text(encoding="utf-8"))
    test, z = profiles(test_paths, nominal, with_targets=False)
    assert set(controls["training_cells"]).isdisjoint(test.cell)
    if label == "XJTU_B5" and (result_folder(label) / "test_predictions_without_labels.csv").exists():
        prior = pd.read_csv(result_folder(label) / "test_predictions_without_labels.csv")
        pd.testing.assert_frame_equal(test, prior[test.columns], check_exact=True)
        base = {name: prior[f"Single_{name}"].to_numpy() for name in CANDIDATES}
        assert all(controls["recipes"][f"Single_{name}"]["members"][name]["filter"] == locked["filters"][name]
                   for name in CANDIDATES)
    else:
        dev, x = profiles(train_paths, nominal, with_targets=True)
        assert sorted(dev.cell.unique()) == controls["training_cells"]
        raw = predict_filters(dev, x["CatBoost_raw"], test, z["CatBoost_raw"], kan, device,
                              train_options=locked["formation"])
        indices = np.flatnonzero(scoreable(dev))
        for name in MODELS:
            if name not in raw:
                raw[name] = learner(name, dev, x[name], indices, z[name], kan, device)
        base = {name: apply_filter(test, raw[name], locked["filters"][name]) for name in CANDIDATES}
    evaluate_forecasts(label, CANDIDATES, payload, test, base, test_paths, folder)


def score_targets(test, test_paths, nominal):
    """Attach measured capacity by battery and original cycle ordinal."""
    paths = {path.relative_to(REPO / "Data").as_posix(): path for path in test_paths}
    if len(paths) != len(test_paths) or set(paths) != set(test.cell):
        raise ValueError("Test batteries do not match the capacity source files")
    if test.duplicated(["cell", "cycle"]).any():
        raise ValueError("Duplicate test battery and cycle")
    result = np.empty(len(test), dtype=np.float32)
    for name, positions in test.groupby("cell", sort=False).indices.items():
        cycles = test.cycle.iloc[positions].to_numpy()
        capacity = pd.read_csv(paths[name], usecols=["capacity"]).capacity.to_numpy()
        if not np.issubdtype(cycles.dtype, np.integer) or (cycles < 0).any() or (cycles >= len(capacity)).any():
            raise ValueError(f"Invalid test cycle ordinal for {name}")
        result[positions] = (capacity[cycles] / nominal).astype(np.float32)
    return test.assign(target=result)


def evaluate_forecasts(label, candidates, payload, test, base, test_paths, folder, *, postprocess=None):
    dataset, _, group, nominal = COHORTS[NAMES.index(label)]
    locked = json.loads(payload)
    if tuple(base) != tuple(candidates) or {"target", "capacity"} & set(test):
        raise ValueError("Unexpected candidates or measured capacity in the prediction rows")
    recipes = [recipe["weights_pct"] for recipe in locked["subsets"]]
    if not recipes or any(set(recipe) - set(candidates) for recipe in recipes):
        raise ValueError("Empty ensemble list or unknown ensemble member")
    weights = np.array([[recipe.get(name, 0) for recipe in recipes] for name in candidates])
    if not (weights >= 0).all() or not (weights.sum(axis=0) == 100).all():
        raise ValueError("Weights must be nonnegative and sum to 100 per ensemble")
    forecasts = np.column_stack(list(base.values()))
    if forecasts.shape != (len(test), len(candidates)) or not np.isfinite(forecasts).all():
        raise ValueError("Test forecasts must align with the rows and contain finite values")
    matrix = forecasts @ (weights / 100)
    archive = {}
    if postprocess is not None:
        adjusted = np.asarray(postprocess(matrix), dtype=float)
        if adjusted.shape != matrix.shape or not np.isfinite(adjusted).all():
            raise ValueError("Postprocessed forecasts must align with the locked recipes")
        matrix = adjusted
        archive = dict(final_predictions=matrix, recipe_names=np.asarray([row["recipe"] for row in locked["subsets"]]))
    np.savez_compressed(folder / "base_predictions_without_labels.npz", base=forecasts,
                        weights_pct=weights, candidate_names=np.asarray(candidates), **archive)
    test.to_csv(folder / "test_rows_without_labels.csv", index=False)

    reference, paper, workbook = [pd.read_csv(TABLE / f"{name}.csv")
                                  for name in ("test_predictions", "published_table71", "published_workbook_check")]
    test = score_targets(test, test_paths, nominal)
    matched = reference.loc[reference.dataset.eq(dataset) & reference.group.eq(group)].reset_index(drop=True)
    matched = matched.assign(target=matched.target.astype(np.float32))
    idx = held_out_order(test, matched)
    keep = scoreable(test)
    complete = test.loc[keep].reset_index(drop=True)
    article_rmse, article_mape = score_matrix(dataset, matched, matrix[idx], True)
    full_rmse, full_mape = score_matrix(dataset, complete, matrix[keep], False)
    for n in (0, matrix.shape[1] - 1):
        a = author_metric_audit(dataset, matched.target.to_numpy(), matrix[idx, n])
        b = aggregate(complete, matrix[keep, n])
        np.testing.assert_allclose([article_rmse[n], article_mape[n], full_rmse[n], full_mape[n]],
                                   [a["author_rmse"], a["author_mape"], b["macro_rmse"], b["macro_mape"]], rtol=0, atol=1e-8)
    bounds = paper_thresholds(dataset, group, paper, workbook)
    result = pd.DataFrame(locked["subsets"]).assign(label=label, dataset=dataset, group=group,
        matched_rows=len(matched), full_rows=len(complete), test_cells=test.cell.nunique(),
        author_rmse=article_rmse, author_mape=article_mape, full_rmse=full_rmse, full_mape=full_mape,
        locked_sha256=hashlib.sha256(payload).hexdigest(), **bounds)
    for key in ("table", "workbook"):
        result[f"both_below_{key}"] = result.author_rmse.lt(bounds[f"{key}_rmse"]) & result.author_mape.lt(bounds[f"{key}_mape"])
    result["weights_pct"] = result.weights_pct.map(lambda row: json.dumps(row, separators=(",", ":")))
    result.to_csv(folder / "all_subset_metrics.csv", index=False)
    row = result.iloc[0]
    print(f"{label}: {row.recipe} {row.weights_pct} -> {row.author_rmse:.5f}/{row.author_mape:.5f}; "
          f"full {row.full_rmse:.5f}/{row.full_mape:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("lock", "seal", "test"), required=True)
    parser.add_argument("--groups", choices=NAMES, nargs="+", default=NAMES)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "seal":
        seal()
        raise SystemExit(0)
    kan = None
    if args.stage == "test":
        manifest = json.loads((OUT / "global_lock.json").read_text(encoding="utf-8"))
        verify_locks(manifest)
        kan = author_module().KAN
    with threadpool_limits(limits=2 if args.stage == "lock" else 3):
        for label in args.groups:
            marker = "all_subsets_locked.json" if args.stage == "lock" else "all_subset_metrics.csv"
            if args.resume and (OUT / label / marker).exists():
                continue
            if args.stage == "lock":
                lock(label)
            else:
                evaluate(label, torch.device("cuda"), kan)


if __name__ == "__main__":
    main()
