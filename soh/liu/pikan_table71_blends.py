"""Cell-disjoint stacking and fixed mixtures with the released PIKAN checkpoint."""

import argparse
import json

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from soh.liu.pikan_table71 import aggregate, author_metric_audit, cell_files
from soh.liu.pikan_table71_challengers import estimator, inputs, make_reader
from soh.liu.pikan_table71_filters import apply_filter
from recharge_baseline.pikan_catboost import author_module
from soh.xjtu.xjtu_b1_cellwise_upgrade import fit_blend, poly_ridge
from soh.xjtu.xjtu_b1_gpu_upgrade import predict, train
from soh.xjtu.xjtu_matched_upgrade import TrendKernel
from soh.constants import (
    B1NetworkConfig as Config,
    LIU_COHORTS as COHORTS,
    LIU_OUT as TABLE,
    TABLE71_BLENDS_EPOCHS as EPOCHS,
    TABLE71_BLENDS_FIXED_WEIGHTS as FIXED_WEIGHTS,
    TABLE71_BLENDS_KEYS as KEYS,
    TABLE71_BLENDS_MODEL_NAMES as MODEL_NAMES,
    TABLE71_BLENDS_NAMES as NAMES,
    TABLE71_BLENDS_OUT as OUT,
    TABLE71_BLENDS_POLICIES as POLICIES,
)


def view_matrices(data):
    raw_columns = [4, 5, 12, 13, 16, 18 + 4, 18 + 5, 18 + 12, 18 + 13]
    matrices = {
        "CatBoost_raw": data["raw"], "CatBoost_combined": data["combined"],
        "HistGB_combined": data["combined"], "Ridge_normalized": data["normalized"],
        "TrendKernel": np.column_stack([data["normalized"], data["raw"][:, raw_columns]]),
        "PhysicsKAN": data["normalized"],
    }
    return {key: np.where(np.isfinite(values), values, np.nan) for key, values in matrices.items()}


def training_rows(indices, limit):
    if len(indices) <= limit:
        return indices
    return indices[np.linspace(0, len(indices) - 1, limit, dtype=int)]


def fit_predict(name, x, z, frame, indices, kan, device, seeds):
    if name == "PhysicsKAN":
        rows = training_rows(indices, 15000)
        config = Config("KAN", "normalized", .20)
        forecasts = []
        for seed in seeds:
            model, scale = train(config, seed, kan, x, frame, rows, device, epochs=EPOCHS, batch_size=1024)
            forecasts.append(predict(model, scale, z, device))
        return np.mean(forecasts, axis=0).astype(float)

    if name.startswith("CatBoost"):
        model = CatBoostRegressor(
            iterations=420, depth=5, learning_rate=.06, l2_leaf_reg=5, thread_count=3,
            random_seed=42, verbose=False, allow_writing_files=False,
        )
        limit = 45000
    elif name == "HistGB_combined":
        model, limit = estimator("HistGB"), 45000
    elif name == "Ridge_normalized":
        model, limit = poly_ridge(20), 35000
    else:
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), TrendKernel(alpha=.12, scale=.5))
        limit = 1450
    rows = training_rows(indices, limit)
    model.fit(x[rows], frame.target.to_numpy()[rows])
    return model.predict(z)


def policy_values(frame, values, policy):
    if policy == "linear15":
        from soh.xjtu.xjtu_b1_cellwise_upgrade import filtered

        return filtered(frame, values, 15, 1)
    return apply_filter(frame, values, policy)


def validation_choices(dev, oof):
    forecasts = {}
    trials = []
    for method, estimate in oof.items():
        for policy in POLICIES:
            key = method, policy
            forecasts[key] = policy_values(dev, estimate, policy)
            trials.append(dict(method=method, policy=policy, **aggregate(dev, forecasts[key])))
    quality = pd.DataFrame(trials)
    measures = quality[["macro_rmse", "macro_mape"]]
    ratios = measures / measures.min()
    quality = quality.assign(joint=ratios.max(axis=1), average=ratios.mean(axis=1)).sort_values(["joint", "average"])
    choices = quality.drop_duplicates("method")
    key_by_model = {row.method: (row.method, row.policy) for row in choices.itertuples()}
    components = {name: forecasts[key] for name, key in key_by_model.items()}
    cell_size = dev.groupby("cell").cell.transform("size").to_numpy()
    importance = 1 / cell_size / np.clip(dev.target.to_numpy(), .5, 1.2)
    weights = fit_blend(components, dev.target.to_numpy(), importance)
    return quality, key_by_model, dict(zip(components, weights, strict=True))


def prior_predictions(label, test):
    variants = {}
    if label.startswith("XJTU"):
        batch = int(label[-1])
        history = TABLE / "xjtu_physics_modes" / f"B{batch}" if batch != 5 else TABLE / "rw_physics_recovery_filter"
        cases = ((history / "predictions.csv", "previous_physics", "physics_neural_filter_"),)
        if batch == 4:
            cases += ((TABLE / "xjtu_confirm/stack_B4/predictions.csv", "previous_stack", "ensemble"),)
    elif label == "MIT":
        cases = ((TABLE / "mit_physics_blend/predictions.csv", "previous_physics", "prediction_"),)
    else:
        return variants

    for path, name, prefix in cases:
        frame = pd.read_csv(path)
        candidates = [c for c in frame if c == prefix or (c.startswith(prefix) and c[len(prefix):].isdigit())]
        if not candidates:
            continue
        row_keys = ["cell", "cycle"]
        merged = test[row_keys + ["target"]].merge(frame[row_keys + ["target"] + candidates],
                                                   on=row_keys, suffixes=("", "_archive"), validate="one_to_one")
        if len(merged) != len(test):
            raise ValueError(f"Prediction coverage mismatch: {path}")
        np.testing.assert_array_equal(merged.target.to_numpy(dtype=np.float32), merged.target_archive.to_numpy(dtype=np.float32))
        variants[name] = merged[candidates].mean(axis=1).to_numpy()
    return variants


def paper_thresholds(dataset, group, paper, workbook):
    rows = paper.loc[paper.dataset.eq(dataset) & paper.group.eq(group)]
    exact = workbook.loc[workbook.dataset.eq(dataset) & workbook.group.eq(group)]
    return {**{f"table_{metric.lower()}": float(value) for metric, value in rows.groupby("metric").converted_value.min().items()},
            **{f"workbook_{metric.lower()}": float(value * 100) for metric, value in exact.groupby("metric").workbook_mean.min().items()}}


def run_case(case, label, reader, refs, paper, workbook, kan, device):
    dataset, batch, group, nominal = case
    dest = OUT / label
    dest.mkdir(parents=True, exist_ok=True)
    train_cells, test_cells = cell_files(dataset, batch, group)
    assert set(train_cells).isdisjoint(test_cells)
    dev, data = inputs(reader, train_cells, nominal)
    x = view_matrices(data)
    folds = list(GroupKFold(n_splits=3).split(dev, groups=dev.cell))
    oof = {method: np.full(len(dev), np.nan) for method in MODEL_NAMES}
    print(f"{label}: {dev.cell.nunique()} training cells, {len(dev)} rows", flush=True)
    for n, (fit, valid) in enumerate(folds, start=1):
        assert set(dev.cell.iloc[fit]).isdisjoint(dev.cell.iloc[valid])
        for method in MODEL_NAMES:
            oof[method][valid] = fit_predict(method, x[method], x[method][valid], dev, fit, kan, device, (42,))
        print(f"{label}: OOF {n}/{len(folds)}", flush=True)
    if not all(np.isfinite(v).all() for v in oof.values()):
        raise ValueError(f"OOF predictions are incomplete for {label}")
    quality, selected, weights = validation_choices(dev, oof)
    top = quality.iloc[0].method
    kan_policy = selected["PhysicsKAN"][1]
    selection = dict(dataset=dataset, group=group, epochs=EPOCHS, full_kan_seeds=[42, 137],
                     train_cells=dev.cell.unique().tolist(), folds=[dev.cell.iloc[v].unique().tolist() for _, v in folds],
                     filters={name: key[1] for name, key in selected.items()}, top_oof=top, oof_blend=weights,
                     released_checkpoint_mix_fractions=FIXED_WEIGHTS,
                     released_calibration="Transfer the smoothing policy selected on cross-fitted PhysicsKAN. Fixed convex mixtures are reported separately.",
                     input_protocol="Published filtered rows and whole-cell min-max for normalized components. Raw CatBoost avoids full-cell min-max.")
    (dest / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    quality.to_csv(dest / "validation.csv", index=False)
    dev.assign(**oof).to_csv(dest / "oof_predictions.csv", index=False)

    test, test_views = inputs(reader, test_cells, nominal)
    reference = refs.loc[refs.dataset.eq(dataset) & refs.group.eq(group)].reset_index(drop=True)
    pd.testing.assert_frame_equal(test[KEYS], reference[KEYS], check_exact=True)
    y = test.target.to_numpy()
    np.testing.assert_array_equal(y, reference.target.to_numpy(dtype=np.float32))
    z = view_matrices(test_views)
    aligned = {}
    for method in MODEL_NAMES:
        pred = fit_predict(method, x[method], z[method], dev, np.arange(len(dev)), kan, device, (42, 137))
        aligned[method] = policy_values(test, pred, selected[method][1])
    blend = np.column_stack([aligned[name] for name in weights]) @ np.asarray(list(weights.values()))
    raw = reference.raw.to_numpy()
    pikan = policy_values(test, raw, kan_policy)
    alternatives = {
        "OOF_stack": blend, "OOF_single": aligned[top], "Released_PIKAN": raw,
        "Released_PIKAN_causal": pikan, **aligned,
    }
    alternatives.update({f"PIKAN_{int(w * 100)}_stack": w * pikan + (1 - w) * blend for w in FIXED_WEIGHTS})
    for name, forecast in prior_predictions(label, test).items():
        alternatives[name] = forecast
        alternatives[f"PIKAN_50_{name}"] = .5 * (pikan + forecast)
    bounds = paper_thresholds(dataset, group, paper, workbook)
    rows = []
    for method, estimate in alternatives.items():
        assert np.isfinite(estimate).all()
        metric = author_metric_audit(dataset, y, estimate)
        row = dict(label=label, dataset=dataset, group=group, method=method, test_rows=len(test), test_cells=len(test_cells),
                   **bounds, **aggregate(test, estimate), **metric)
        for name in ("table", "workbook"):
            row[f"both_below_{name}"] = (row["author_rmse"] < bounds[f"{name}_rmse"]
                                        and row["author_mape"] < bounds[f"{name}_mape"])
        rows.append(row)
    test.assign(**alternatives).to_csv(dest / "predictions.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(dest / "metrics.csv", index=False)
    focus = result.loc[result.method.isin(["OOF_stack", "Released_PIKAN_causal", "PIKAN_50_stack"])]
    print(f"{label} complete\n{focus[['method', 'author_rmse', 'author_mape', 'both_below_table']].to_string(index=False)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda")
    reader = make_reader()
    kan = author_module().KAN
    refs, paper, workbook = [pd.read_csv(TABLE / f"{name}.csv")
                             for name in ("test_predictions", "published_table71", "published_workbook_check")]
    with threadpool_limits(limits=3):
        for label in args.groups:
            if args.resume and (OUT / label / "metrics.csv").is_file():
                continue
            run_case(COHORTS[NAMES.index(label)], label, reader, refs, paper, workbook, kan, device)


if __name__ == "__main__":
    main()
