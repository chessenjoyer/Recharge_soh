"""Compare point estimators using the original PI-EKAN XJTU CSVs and splits."""

import ast
import importlib.util
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, RobustScaler, StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from soh.xjtu.xjtu_matched_upgrade import past_only_filter
from soh.constants import (
    XJTU_MATCHED_UPGRADE_FILTERS as FILTERS,
    XJTU_PIEKAN_MATCHED_BENCHMARK_ARCHIVE as ARCHIVE,
    XJTU_PIEKAN_MATCHED_BENCHMARK_AUTHOR as AUTHOR,
    XJTU_PIEKAN_MATCHED_BENCHMARK_CSV as CSV,
    XJTU_PIEKAN_MATCHED_BENCHMARK_OUT as OUT,
    XJTU_PIEKAN_MATCHED_BENCHMARK_SEEDS as SEEDS,
)


def metric(frame):
    y, p = frame.target.to_numpy(dtype=float), frame.prediction.to_numpy(dtype=float)
    abs_error = np.abs(y - p)
    cell_rmse = np.sqrt(frame.assign(se=abs_error ** 2).groupby("cell").se.mean()) * 100
    return dict(mae=abs_error.mean() * 100, mape=(abs_error / np.abs(y)).mean() * 100,
                rmse=np.sqrt((abs_error ** 2).mean()) * 100, cell_macro_rmse=cell_rmse.mean(),
                worst_cell_rmse=cell_rmse.max())


def grid():
    for depth in (3, 5, 7):
        yield f"CatBoost depth {depth}", lambda seed, d=depth: CatBoostRegressor(
            depth=d, iterations=750, learning_rate=.05, random_seed=seed, thread_count=3,
            allow_writing_files=False, verbose=False)
    for leaves in (7, 15, 31):
        yield f"HistGB leaves {leaves}", lambda seed, l=leaves: HistGradientBoostingRegressor(
            max_leaf_nodes=l, max_iter=350, min_samples_leaf=15, l2_regularization=.2,
            learning_rate=.05, random_state=seed, early_stopping=False)
    for c in (.1, 1, 5):
        for gamma in (.025, .1):
            yield f"SVR C{c} gamma{gamma}", lambda seed, c=c, g=gamma: make_pipeline(
                RobustScaler(quantile_range=(10, 90)), SVR(C=c, gamma=g, epsilon=.001, cache_size=512))
    for degree in (2, 3):
        for alpha in (1, 25, 150):
            yield f"Polynomial Ridge degree {degree} alpha {alpha}", lambda seed, d=degree, a=alpha: make_pipeline(
                StandardScaler(), PolynomialFeatures(d, include_bias=False), StandardScaler(), Ridge(alpha=a))
    for leaf in (4, 16):
        yield f"ExtraTrees leaf {leaf}", lambda seed, leaf=leaf: ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=leaf, max_features=.9, random_state=seed, n_jobs=3)


def inputs(*, author=AUTHOR):
    csv = author / CSV.relative_to(AUTHOR)
    if not (author / "dataloader/dataloader.py").is_file() or not csv.is_dir():
        raise FileNotFoundError(f"Missing PI-EKAN source or NCM feature CSVs in {author}. See experiments/soh/README.md.")
    spec = importlib.util.spec_from_file_location("yohannes_loader", author / "dataloader/dataloader.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    args = SimpleNamespace(normalization_method="min-max", batch_size=256)
    data = loader.load_dataset(args, loader.get_dataset_config("NCM", dataset_dir=csv))
    x1, x2, y1, y2 = (a.numpy() for a in data["train"].dataset.tensors)
    x = np.concatenate([x1, x2])
    y = np.concatenate([y1, y2]).ravel()
    meta = {}
    input_by_part = {}
    for part in ("valid", "test"):
        x1, _, y1, _ = data[part].dataset.tensors
        input_by_part[part] = x1.numpy()
        meta[part] = pd.DataFrame(dict(cell=data["sample_cells"][part], cycle=data["sample_cycle_indices"][part],
                                      target=y1.numpy().ravel()))
    return data, x, y, input_by_part, meta


def checked_archive(data, test_frame, *, archive=ARCHIVE):
    reference = []
    for run, seed in enumerate(SEEDS, 1):
        folder = archive / f"Experiment_{run}"
        log = (folder / "logs").read_text(encoding="utf-8")
        for key, marker in (("train_cells", "TRAIN  cells"), ("val_cells", "VAL    cells"), ("test_cells", "TEST   cells")):
            line, = [line for line in log.splitlines() if marker in line]
            if ast.literal_eval(line.split(": ", 1)[1]) != data[key]:
                raise ValueError(f"PI-EKAN cell IDs differ in experiment {run}")
        y = np.load(folder / "true_label.npy", allow_pickle=False).ravel()
        if not np.array_equal(y, test_frame.target):
            raise ValueError(f"PI-EKAN test labels or order differs in experiment {run}")
        p = np.load(folder / "pred_label.npy", allow_pickle=False).ravel()
        reference.append(test_frame.assign(prediction=p, seed=seed, model="PI-EKAN (author archive)"))
    return reference


def other_archived_models(test_frame, *, archive=ARCHIVE):
    baselines = archive.parents[1] / "Baseline"
    references = []
    for folder_name, model in (("EKAN_SOH", "EKAN"), ("PINN_MLP_SOH", "PINN"), ("BC_PINN", "BC-PINN")):
        for run, seed in enumerate(SEEDS, 1):
            folder = baselines / folder_name / "NCM" / f"Experiment_{run}"
            y = np.load(folder / "true_label.npy", allow_pickle=False).ravel()
            if not np.array_equal(y, test_frame.target):
                raise ValueError(f"{model}: test target mismatch in run {run}")
            prediction = np.load(folder / "pred_label.npy", allow_pickle=False).ravel()
            references.append(test_frame.assign(prediction=prediction, seed=seed, model=f"{model} (author archive)"))
    return references


def checkpoint_ensemble(inputs_by_part, meta, reference):
    """Select nonnegative ensemble weights and past-only filtering on validation."""
    sys.path.insert(0, str(AUTHOR))
    from model.pi_ekan import PIEfficientKAN

    x = torch.from_numpy(np.concatenate([inputs_by_part["valid"], inputs_by_part["test"]]))
    offsets = [len(meta["valid"])]
    inference = []
    globals_ok = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType]
    model = PIEfficientKAN([8, 20, 1]).eval()
    with torch.inference_mode(), torch.serialization.safe_globals(globals_ok):
        for run, archived in enumerate(reference, 1):
            folder = ARCHIVE / f"Experiment_{run}"
            checkpoint = torch.load(folder / "model.pth", weights_only=True, map_location="cpu")
            model.load_state_dict(checkpoint["solution_u"])
            prediction = model(x).numpy().ravel()
            np.testing.assert_allclose(prediction[offsets[0]:], archived.prediction, atol=3e-6, rtol=0)
            inference.append(prediction)
    valid, test = np.split(np.column_stack(inference), offsets, axis=0)
    uniform = np.full(valid.shape[1], 1 / valid.shape[1])
    target = meta["valid"].target.to_numpy()
    plan = []
    for window, order in FILTERS:
        v = np.column_stack([past_only_filter(meta["valid"].assign(prediction=column), window, order).prediction
                             for column in valid.T])
        for penalty in (0.1, 1.0, 10.0):
            result = minimize(lambda w: np.mean((100 * (v @ w - target)) ** 2)
                              + penalty * np.sum((w - uniform) ** 2), uniform, method="SLSQP",
                              bounds=[(0, 1)] * len(uniform),
                              constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                              options={"ftol": 1e-11})
            if not result.success:
                raise ValueError(f"PI-EKAN validation optimization failed: {result.message}")
            dev = metric(meta["valid"].assign(prediction=v @ result.x))["rmse"]
            plan.append((dev, window, order, result.x, penalty))
        dev_uniform = metric(meta["valid"].assign(prediction=v @ uniform))["rmse"]
        plan.append((dev_uniform, window, order, uniform, "uniform"))
    dev, window, order, weights, penalty = min(plan, key=lambda item: item[0])
    info = dict(validation_rmse=float(dev), weights=weights.tolist(), penalty=penalty,
                window=window, order=order, checkpoints_verified=len(reference))
    (OUT / "checkpoint_ensemble_selection.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    filtered = np.column_stack([past_only_filter(meta["test"].assign(prediction=column), window, order).prediction
                                for column in test.T])
    out = meta["test"].assign(prediction=filtered @ weights)
    out.to_csv(OUT / "checkpoint_ensemble_predictions.csv", index=False)
    return metric(out)


def fit(x, y, x_other, other, build, seed):
    model = build(seed).fit(x, y)
    return model, other.assign(prediction=model.predict(x_other).reshape(-1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, x, y, xs, meta = inputs()
    reference = checked_archive(data, meta["test"])
    reference_ensemble = metric(meta["test"].assign(
        prediction=np.mean([frame.prediction.to_numpy() for frame in reference], axis=0)))
    (OUT / "pi_ekan_mean_prediction.json").write_text(json.dumps(reference_ensemble, indent=2), encoding="utf-8")
    ensemble_metric = checkpoint_ensemble(xs, meta, reference)
    (OUT / "checkpoint_ensemble_metrics.json").write_text(json.dumps(ensemble_metric, indent=2), encoding="utf-8")
    print(f"Validation-weighted PI-EKAN checkpoints: test RMSE {ensemble_metric['rmse']:.4f} pp", flush=True)
    original = [*reference, *other_archived_models(meta["test"])]
    trials, candidates = [], {}
    specs = dict(grid())
    with threadpool_limits(limits=3):
        for name, build in specs.items():
            _, raw = fit(x, y, xs["valid"], meta["valid"], build, 43)
            family = name.split()[0]
            for window, order in FILTERS:
                dev = past_only_filter(raw, window, order)
                row = dict(model=name, family=family, window=window, order=order, **metric(dev))
                trials.append(row)
                if family not in candidates or row["rmse"] < candidates[family][0]["rmse"]:
                    candidates[family] = row, dev
        ranked = sorted(candidates.items(), key=lambda item: item[1][0]["rmse"])
        a, b = ranked[:2]
        first, second = a[1][1], b[1][1]
        weight = min(np.linspace(0, 1, 11), key=lambda w: metric(
            first.assign(prediction=w * first.prediction + (1 - w) * second.prediction))["rmse"])
        (OUT / "selection.json").write_text(json.dumps({
            "upstream_commit": "40efbcdbea2e04dd28c0190d50e6bd1ffd276aaa",
            "train_cells": data["train_cells"], "val_cells": data["val_cells"], "test_cells": data["test_cells"],
            "n_train_pairs": len(x) // 2, "n_validation_rows": len(meta["valid"]), "n_test_rows": len(meta["test"]),
            "author_target_parity_runs": len(reference),
            "winner": a[1][0], "blend_families": [a[0], b[0]], "blend_weight_first": float(weight),
            "candidates": {family: item[0] for family, item in candidates.items()},
        }, indent=2), encoding="utf-8")
        forecasts = list(original)
        for seed in SEEDS:
            chosen = {}
            for family, (row, _) in candidates.items():
                _, raw = fit(x, y, xs["test"], meta["test"], specs[row["model"]], seed)
                prediction = past_only_filter(raw, row["window"], row["order"])
                chosen[family] = prediction.prediction
                forecasts.append(prediction.assign(seed=seed, model=row["model"]))
            ensemble = weight * chosen[a[0]] + (1 - weight) * chosen[b[0]]
            forecasts.append(meta["test"].assign(prediction=ensemble, seed=seed, model="Validation blend"))
            print(f"Completed aligned seed {seed}", flush=True)
    preds = pd.concat(forecasts, ignore_index=True)
    results = pd.DataFrame([dict(model=model, seed=int(seed), **metric(frame))
                            for (model, seed), frame in preds.groupby(["model", "seed"])])
    results.to_csv(OUT / "metrics_per_seed.csv", index=False)
    preds.to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(trials).sort_values("rmse").to_csv(OUT / "validation.csv", index=False)
    summary = results.drop(columns="seed").groupby("model").agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary = summary.sort_values("rmse_mean")
    summary.to_csv(OUT / "metrics.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
