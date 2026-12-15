"""Refit the Table 7.1 model families with complete sensor profiles."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts, round_simplex
from soh.liu.pikan_author_honest_blends import (
    adjacent_pairs,
    author_class,
    offline_charge,
    offline_minmax,
    predict_extra,
    smooth,
)
from soh.liu.pikan_causal_blend_search import features, learner, scoreable
from soh.liu.pikan_group_ensembles import fit_opt
from soh.liu.pikan_table71 import cell_files
from soh.liu.pikan_table71_blends import training_rows
from soh.liu.pikan_wide_blends import predict_added
from soh.liu.pikan_xjtu_b1_robust_loss import train as train_robust
from recharge_baseline.pikan_catboost import author_module
from soh.xjtu.xjtu_b1_gpu_upgrade import predict, train
from soh.xjtu.xjtu_rw_filter_blend_audit import predict_filters
from soh.constants import (
    B1NetworkConfig as Config,
    CAUSAL_BLEND_SEARCH_MODELS as MODELS,
    CAUSAL_BLEND_SEARCH_SIGNALS as SIGNALS,
    DEFAULT_SEED as SEED,
    FULL_HISTORY_ADDED as ADDED,
    FULL_HISTORY_OUT as OUT,
    FULL_HISTORY_POLICIES as POLICIES,
    FULL_HISTORY_SEED_RECORD as SEED_RECORD,
    LIU_COHORTS as COHORTS,
    LIU_OUT as TABLE,
    LIU_REPO as REPO,
    TABLE71_BLENDS_NAMES as NAMES,
    XJTU_B1_ROBUST_LOSS_LOSSES as LOSSES,
)


def seed_experiment():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def read_profiles(paths, nominal=None, *, repo=REPO):
    rows, blocks = [], {}
    for path in paths:
        raw = pd.read_csv(path, usecols=[*SIGNALS, "capacity"] if nominal is not None else list(SIGNALS))
        raw = raw.replace([np.inf, -np.inf], np.nan)
        signal = raw.loc[:, SIGNALS]
        frame = pd.DataFrame({
            "cell": path.relative_to(repo / "Data").as_posix(),
            "cycle": np.arange(len(signal)),
            "observable": signal.notna().any(axis=1),
        })
        if nominal is not None:
            frame["target"] = (raw.capacity / nominal).astype(np.float32)
        view = features(signal)
        sensor_history = offline_minmax(frame, view["CatBoost_raw"].iloc[:, :17].to_numpy(np.float32))
        # Raw units stay available to the learners alongside the full-profile coordinates.
        profile = {"sensor_history": sensor_history}
        for name, block in view.items():
            profile[name] = np.column_stack([block.to_numpy(np.float32), sensor_history])
        for name, values in profile.items():
            blocks.setdefault(name, []).append(values)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True), {name: np.concatenate(parts) for name, parts in blocks.items()}


def unchanged(x, z):
    return x, z


def soft_age(x, z):
    transformed = []
    for view in (x, z):
        data = view.copy()
        data[:, -1] = np.tanh(1.5 * data[:, -1]) / np.tanh(1.5)
        transformed.append(data)
    return transformed


def fit_neural(name, frame, x, fit, z, kan, device, epochs):
    rows = training_rows(fit, 8000)
    median = pd.DataFrame(x[rows]).median().fillna(0).to_numpy(dtype=np.float32)
    x, z = (np.where(np.isfinite(matrix), matrix, median) for matrix in (x, z))
    physics = name == "PhysicsKAN"
    config = Config("KAN" if physics else "MLP", "full_history", .20 if physics else 0)
    model, scale = train(config, SEED, kan, x, frame, rows, device, epochs=epochs, batch_size=1024)
    return predict(model, scale, z, device).astype(float)


def fit_models(label, train_set, held_set, classes, budget, transfer=None):
    frame, x = train_set
    held, z = held_set
    assert "target" not in held and set(frame.cell).isdisjoint(held.cell)
    rows = np.flatnonzero(scoreable(frame))
    opt, medium, kan = classes
    device = torch.device(budget.device)
    started = time.monotonic()
    fit_tabular = partial(learner, tree_iterations=budget.tree_iterations)
    forecasts = predict_filters(
        frame, x["CatBoost_raw"], held, z["CatBoost_raw"], kan, device,
        train_options=dict(batch_size=1024, max_batches=budget.filter_batches, epochs=budget.filter_epochs),
        anchor_learner=fit_tabular,
    )
    for name in MODELS:
        if name not in forecasts and name != "PhysicsKAN":
            forecasts[name] = fit_tabular(name, frame, x[name], rows, z[name], kan, device)
    forecasts["PhysicsKAN"] = fit_neural("PhysicsKAN", frame, x["PhysicsKAN"], rows, z["PhysicsKAN"],
                                        kan, device, budget.neural_epochs)
    forecasts["MLP_history"] = fit_neural("MLP", frame, x["CatBoost_history"], rows, z["CatBoost_history"],
                                          kan, device, budget.neural_epochs)
    forecasts["ExtraTrees_history"] = predict_added("ExtraTrees_history", frame, x["CatBoost_history"], rows,
                                                   z["CatBoost_history"])
    for name in ADDED[2:]:
        forecasts[name] = predict_extra(name, x["sensor_history"][rows], frame.target.to_numpy()[rows],
                                        z["sensor_history"], offline_charge(x["CatBoost_raw"])[rows],
                                        offline_charge(z["CatBoost_raw"]))
    if transfer is not None:
        pool, values = transfer
        assert set(pool.cell).isdisjoint(held.cell)
        keep = np.flatnonzero(scoreable(pool))
        forecasts["TransferRidge"] = Ridge(alpha=2.).fit(values[keep], pool.target.to_numpy()[keep]).predict(
            z["sensor_history"]
        )

    snapshots = tuple(sorted({budget.pikan_epochs * 2 // 3, budget.pikan_epochs * 5 // 6, budget.pikan_epochs}))
    raw, test = x["sensor_history"], z["sensor_history"]
    left, right = adjacent_pairs(frame, scoreable(frame))
    pair_sample = training_rows(np.arange(len(left)), budget.pair_limit)
    pairs = left[pair_sample], right[pair_sample]
    print(f"{label} tabular, KAN/MLP and filters ready; training PIKAN on {len(pair_sample)} pairs", flush=True)
    for name, cls, scaling, coefficients in (
        ("PIKAN_Medium", medium, unchanged, (.001, .001)),
        ("PIKAN_PDE", medium, unchanged, (.01, .001)),
        ("PIKAN_Opt", opt, unchanged, (.001, .001)),
        ("PIKAN_Opt_SoftAge", opt, soft_age, (.001, .001)),
    ):
        forecasts[name] = fit_opt(cls, frame, raw, test, snapshots=snapshots,
                                  transform=scaling, physics=coefficients, pair_indices=pairs, device=device)["mean"]
    if label == "XJTU_B1":
        for loss in LOSSES:
            forecasts[loss] = train_robust(opt, frame, raw, test, loss, snapshots=snapshots, batch_size=1024,
                                          device=device, pair_indices=pairs)["mean"]
    assert all(np.isfinite(values).all() for values in forecasts.values())
    print(f"{label} fitted {len(forecasts)} base models in {time.monotonic() - started:.0f}s", flush=True)
    return forecasts


def data_for(label):
    dataset, batch, group, nominal = COHORTS[NAMES.index(label)]
    dev_paths, test_paths = cell_files(dataset, batch, group)
    assert set(dev_paths).isdisjoint(test_paths)
    frame, views = read_profiles(dev_paths, nominal)
    saved = TABLE / "group_ensembles" / label / "selection.json"
    snapshot = TABLE.parents[1] / "processed_results/full_history/folds.json"
    if saved.is_file():
        folds = json.loads(saved.read_text(encoding="utf-8"))["folds"]
    elif snapshot.is_file():
        split = json.loads(snapshot.read_text(encoding="utf-8"))[label]
        folds = split["validation_folds"]
        assert set(split["test_cells"]) == {path.relative_to(REPO / "Data").as_posix() for path in test_paths}
    else:
        cv = GroupKFold(n_splits=3).split(frame, groups=frame.cell)
        folds = {cell: i for i, (_, held) in enumerate(cv, start=1) for cell in frame.cell.iloc[held].unique()}
    assert set(folds) == set(frame.cell) and set(folds.values()) == {1, 2, 3}
    return frame, views, folds, test_paths


def xjtu_pool(all_data, fold=None):
    frames, inputs = [], []
    for label in NAMES[:6]:
        frame, views, folds, _ = all_data[label]
        keep = np.ones(len(frame), dtype=bool) if fold is None else frame.cell.map(folds).ne(fold).to_numpy()
        frames.append(frame[keep])
        inputs.append(views["sensor_history"][keep])
    return pd.concat(frames, ignore_index=True), np.concatenate(inputs)


def take(frame, views, mask, targets=True):
    result = frame.loc[mask].reset_index(drop=True)
    if not targets:
        result = result.drop(columns="target")
    return result, {name: values[mask] for name, values in views.items()}


def experiment_settings(budget):
    fields = ("pikan_epochs", "neural_epochs", "filter_epochs", "pair_limit",
              "tree_iterations", "filter_batches", "device")
    return {key: getattr(budget, key) for key in fields if hasattr(budget, key)}


def check_budget(locked, budget):
    defaults = dict(pair_limit=4500, tree_iterations=None, filter_batches=6, device="cuda")
    if {**defaults, **locked["budget"]} != experiment_settings(budget):
        raise ValueError("The saved experiment used a different training budget. Use a separate output directory.")


def freeze(frame, folds, oof, budget):
    keep = scoreable(frame)
    valid = frame.loc[keep].reset_index(drop=True)
    pool = {(name, policy): smooth(frame, estimate, policy)[keep]
            for name, estimate in oof.items() for policy in POLICIES}
    validation = Validation(valid, folds, pool)
    costs, *_ = validation.costs(np.eye(len(pool)), 1)
    filters = {}
    order = np.argsort(costs, kind="stable")
    keys = list(pool)
    for i in order:
        name, policy = keys[i]
        filters.setdefault(name, policy)
    predictions = {name: pool[name, policy] for name, policy in filters.items()}
    judge = Validation(valid, folds, predictions)
    names = tuple(predictions)
    singles = np.eye(len(names))
    recipes = []

    def recipe(weight, role):
        chosen = {name: int(round(value * 100)) for name, value in zip(names, weight, strict=True) if value > 0}
        assert sum(chosen.values()) == 100
        cost, rmse, mape, worst = judge.costs(weight[:, None], len(chosen))
        return dict(recipe=role, weights_pct=chosen, validation_cost=float(cost[0]),
                    validation_rmse=float(rmse[0]), validation_mape=float(mape[0]), worst_fold_ratio=float(worst[0]))

    shortlist = []
    for size in sorted({size for size in (2, 3, 5, 8, 10, len(names)) if size <= len(names)}):
        idx = list(range(size))
        start = np.full(len(idx), 1 / len(idx))
        weights, success = judge.continuous(idx, start)
        w = np.zeros(len(names))
        w[idx] = round_simplex(weights if success else start) / 100
        shortlist.append(recipe(w, f"blend_top_{size}"))
    for index, name in enumerate(names):
        recipes.append(recipe(singles[index], name))
    chosen = min([*shortlist, *recipes], key=lambda item: item["validation_cost"])
    recipes.extend(shortlist)
    recipes.insert(0, {**chosen, "recipe": "selected"})
    return dict(folds=folds, filters=filters, subsets=recipes, selected_from_oof=chosen["recipe"],
                test_targets_used_for_selection=False, history="complete sensor profile per battery",
                budget=experiment_settings(budget), seeds=SEED_RECORD)


def run_group(label, all_data, classes, budget, stage, root):
    folder = root / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "selection.json"
    frame, views, folds, test_paths = all_data[label]
    started = time.monotonic()
    if stage == "train" and path.is_file():
        locked = json.loads(path.read_text(encoding="utf-8"))
        check_budget(locked, budget)
        return
    pooled = label.startswith("XJTU")
    if stage == "train":
        oof = {}
        for fold in (1, 2, 3):
            current = frame.cell.map(folds).eq(fold).to_numpy()
            predicted = fit_models(label, take(frame, views, ~current), take(frame, views, current, False),
                                   classes, budget, xjtu_pool(all_data, fold) if pooled else None)
            for name, estimate in predicted.items():
                oof.setdefault(name, np.full(len(frame), np.nan))[current] = estimate
            print(f"{label} OOF fold {fold}/3 ({time.monotonic() - started:.0f}s)", flush=True)
        locked = freeze(frame, folds, oof, budget)
        pd.DataFrame(oof).assign(cell=frame.cell, cycle=frame.cycle).to_csv(folder / "oof_predictions.csv", index=False)
        staged = path.with_suffix(".tmp")
        staged.write_text(json.dumps(locked, indent=2), encoding="utf-8")
        staged.replace(path)
        print(f"{label} locked: {locked['selected_from_oof']}", flush=True)
        return
    payload = path.read_bytes()
    locked = json.loads(payload)
    assert locked["folds"] == folds
    check_budget(locked, budget)
    result_path = folder / "all_subset_metrics.csv"
    if result_path.is_file():
        stored = pd.read_csv(result_path, usecols=["locked_sha256"])
        assert len(stored) and stored.locked_sha256.eq(hashlib.sha256(payload).hexdigest()).all()
        return
    test, predictors = read_profiles(test_paths)
    fitted = fit_models(label, (frame, views), (test, predictors), classes, budget,
                        xjtu_pool(all_data) if pooled else None)
    bank = {name: smooth(test, fitted[name], policy) for name, policy in locked["filters"].items()}
    assert "target" not in test
    evaluate_forecasts(label, tuple(bank), payload, test, bank, test_paths, folder)
    print(f"{label} tested ({time.monotonic() - started:.0f}s)", flush=True)


def report(root):
    previous_path = TABLE / "neural_benchmark_report/same_features.csv"
    if not previous_path.is_file():
        previous_path = TABLE.parents[1] / "processed_results/neural_benchmark/same_features.csv"
    previous = pd.read_csv(previous_path).set_index("label")
    summary = []
    all_results = []
    for label in NAMES:
        path = root / label / "all_subset_metrics.csv"
        if not path.is_file():
            continue
        data = pd.read_csv(path)
        assert data.recipe.is_unique
        assert data.locked_sha256.eq(hashlib.sha256((path.parent / "selection.json").read_bytes()).hexdigest()).all()
        all_results.append(data)
        row = data.loc[data.recipe.eq("selected")].iloc[0].to_dict()
        row["model_set"] = " + ".join(json.loads(row["weights_pct"]))
        for metric in ("rmse", "mape"):
            row[f"gain_{metric}_pct"] = 100 * (1 - row[f"author_{metric}"] / row[f"table_{metric}"])
            row[f"previous_{metric}"] = previous.loc[label, f"author_{metric}"]
        row["both_below"] = row["both_below_table"] and row["both_below_workbook"]
        summary.append(row)
    if not summary:
        raise RuntimeError("No group metrics are ready")
    pd.concat(all_results, ignore_index=True).to_csv(root / "all_model_metrics.csv", index=False)
    result = pd.DataFrame(summary)
    result.to_csv(root / "summary.csv", index=False)
    print(result[["label", "author_rmse", "table_rmse", "gain_rmse_pct", "author_mape",
                  "table_mape", "gain_mape_pct", "model_set", "both_below"]].round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "train", "test", "report"), default="all")
    parser.add_argument("--groups", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--pikan-epochs", type=int, default=20)
    parser.add_argument("--neural-epochs", type=int, default=20)
    parser.add_argument("--filter-epochs", type=int, default=24)
    parser.add_argument("--filter-batches", type=int, default=6)
    parser.add_argument("--pair-limit", type=int, default=4500)
    parser.add_argument("--tree-iterations", type=int, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.stage == "report":
        report(args.output)
        return
    if min(args.pikan_epochs, args.neural_epochs, args.filter_epochs) < 12:
        parser.error("Use at least 12 epochs per neural training budget")
    if args.pair_limit < 1 or args.filter_batches < 1:
        parser.error("Pair limit and filter batch limit must be positive")
    if args.tree_iterations is not None and args.tree_iterations < 1:
        parser.error("Tree iterations must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("This experiment requires CUDA")
    seed_experiment()
    torch.set_num_threads(2)
    medium = author_class(args.device)
    module = author_module()
    module.device = args.device
    classes = (module.PIKAN_opt, medium, module.KAN)
    required = {*args.groups, *(NAMES[:6] if any(label.startswith("XJTU") for label in args.groups) else ())}
    all_data = {label: data_for(label) for label in NAMES if label in required}
    print("Data ready", flush=True)
    with threadpool_limits(limits=2):
        for label in args.groups:
            for stage in ("train", "test") if args.stage == "all" else (args.stage,):
                run_group(label, all_data, classes, args, stage, args.output)
    if args.stage in ("test", "all"):
        report(args.output)


if __name__ == "__main__":
    main()
