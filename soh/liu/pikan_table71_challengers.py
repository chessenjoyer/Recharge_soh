"""Train joint-RMSE/MAPE challengers on the eleven published PIKAN cell splits."""
import argparse
import importlib.util
import json
from types import SimpleNamespace

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from soh.liu.pikan_table71 import aggregate, author_metric_audit, cell_files, read_profile
from soh.xjtu.xjtu_b1_cellwise_upgrade import filtered
from recharge_baseline.pikan_catboost import author_module
from soh.xjtu.xjtu_b1_cellwise_upgrade import poly_ridge
from soh.constants import (
    LIU_COHORTS as COHORTS,
    LIU_OUT as OUT,
    LIU_REPO as REPO,
    TABLE71_CHALLENGERS_FILTERS as FILTERS,
    TABLE71_CHALLENGERS_MAX_FIT_ROWS as MAX_FIT_ROWS,
    TABLE71_CHALLENGERS_MODELS as MODELS,
)


def estimator(name):
    if name == "PolyRidge":
        return poly_ridge(alpha=20)
    if name == "HistGB":
        return HistGradientBoostingRegressor(
            max_leaf_nodes=27, max_iter=300, min_samples_leaf=10, l2_regularization=.2,
            early_stopping=False, random_state=42,
        )
    return CatBoostRegressor(
        iterations=500, depth=6, learning_rate=.05, l2_leaf_reg=5, thread_count=4,
        random_seed=42, verbose=False, allow_writing_files=False,
    )


def inputs(reader, paths, nominal):
    frames, normalized, raw = [], [], []
    for path in paths:
        values, frame = read_profile(reader, path, nominal)
        frames.append(frame)
        normalized.append(values[:-1, :-1])
        signals = pd.read_csv(path).iloc[frame.cycle].iloc[:, :-1].reset_index(drop=True)
        if len(signals.columns) != 16:
            raise ValueError(f"Unexpected feature count in {path}")
        age = frame.cycle.to_numpy()
        signals = signals.to_numpy(dtype=float)
        smooth = pd.DataFrame(signals).ewm(span=7, adjust=False).mean().to_numpy()
        raw.append(np.column_stack([signals, age, np.sqrt(age + 1), smooth, smooth - signals[0]]))
    clean = np.concatenate(normalized)
    physical = np.concatenate(raw)
    return pd.concat(frames, ignore_index=True), {
        "normalized": clean, "raw": physical, "combined": np.column_stack([clean, physical]),
    }


def fit_model(name, x, y, indices):
    if len(indices) > MAX_FIT_ROWS:
        indices = indices[np.linspace(0, len(indices) - 1, MAX_FIT_ROWS, dtype=int)]
    return estimator(name).fit(x[indices], y[indices])


def choose(rows):
    # Penalize the worse of the two relative gaps to their respective CV minima.
    values = rows[["macro_rmse", "macro_mape"]].to_numpy()
    relative = values / np.maximum(values.min(axis=0), 1e-12)
    rows = rows.assign(joint_ratio=relative.max(axis=1), joint_mean=relative.mean(axis=1))
    return rows.sort_values(["joint_ratio", "joint_mean", "window", "model", "view"])


def candidates(meta, views):
    y = meta.target.to_numpy()
    folds = list(GroupKFold(n_splits=3).split(meta, groups=meta.cell))
    rows = []
    with threadpool_limits(limits=4):
        for name, view in MODELS:
            x = views[view]
            forecast = np.empty(len(y))
            for train, valid in folds:
                forecast[valid] = fit_model(name, x, y, train).predict(x[valid])
            for window, order in FILTERS:
                values = filtered(meta, forecast, window, order)
                rows.append(dict(model=name, view=view, window=window, order=order,
                                 **aggregate(meta, values)))
    return choose(pd.DataFrame(rows)), [meta.cell.iloc[valid].unique().tolist() for _, valid in folds]


def compare_with_table(result, truth, prediction):
    result.update(author_metric_audit(result["dataset"], truth, prediction))
    result["numerically_below_both_table_minima"] = (
        result["author_rmse"] is not None
        and result["author_rmse"] < result["table_min_rmse"]
        and result["author_mape"] < result["table_min_mape"]
    )
    return result


def make_reader():
    author_module()
    spec = importlib.util.spec_from_file_location("pikan_challenger_data", REPO / "dataloader/dataloader.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DF(SimpleNamespace(normalization_method="min-max"))


def run():
    base = OUT / "challengers"
    base.mkdir(parents=True, exist_ok=True)
    reader = make_reader()
    references = pd.read_csv(OUT / "test_predictions.csv")
    comparison = pd.read_csv(OUT / "comparison.csv")
    paper = pd.read_csv(OUT / "published_table71.csv")
    completed = []
    for dataset, number, group, nominal in COHORTS:
        folder = base / (f"{dataset}_B{number + 1}" if number is not None else dataset)
        folder.mkdir(exist_ok=True)
        if (folder / "metrics.json").exists():
            saved = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            previous_predictions = pd.read_csv(folder / "predictions.csv")
            result = compare_with_table(
                saved, previous_predictions.target.to_numpy(dtype=np.float32),
                previous_predictions.prediction.to_numpy(),
            )
            (folder / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            completed.append(result)
            continue
        train, test = cell_files(dataset, number, group)
        dev, views = inputs(reader, train, nominal)
        quality, folds = candidates(dev, views)
        best = quality.iloc[0].to_dict()
        quality.to_csv(folder / "validation.csv", index=False)
        specification = dict(dataset=dataset, group=group, selected=best, validation_cells=folds,
                             max_train_rows=MAX_FIT_ROWS)
        (folder / "selection.json").write_text(json.dumps(specification, indent=2), encoding="utf-8")
        x = views[best["view"]]
        with threadpool_limits(limits=4):
            model = fit_model(best["model"], x, dev.target.to_numpy(), np.arange(len(dev)))
        joblib.dump(model, folder / "model.joblib")
        evaluation, test_views = inputs(reader, test, nominal)
        previous = references.loc[references.dataset.eq(dataset) & references.group.eq(group)].reset_index(drop=True)
        assert evaluation[["cell", "cycle", "next_cycle"]].equals(previous[["cell", "cycle", "next_cycle"]])
        np.testing.assert_array_equal(evaluation.target.to_numpy(), previous.target.to_numpy(dtype=np.float32))
        values = filtered(evaluation, model.predict(test_views[best["view"]]), int(best["window"]), int(best["order"]))
        evaluation.assign(prediction=values).to_csv(folder / "predictions.csv", index=False)
        result = dict(dataset=dataset, group=group, **{key: best[key] for key in ("model", "view", "window", "order")},
                      test_rows=len(evaluation), **aggregate(evaluation, values))
        benchmark = comparison.loc[comparison.dataset.eq(dataset) & comparison.group.eq(group)].iloc[0]
        for suffix in ("raw", "smooth"):
            result[f"macro_both_vs_checkpoint_{suffix}"] = bool(
                result["macro_rmse"] < benchmark[f"macro_rmse_{suffix}"]
                and result["macro_mape"] < benchmark[f"macro_mape_{suffix}"]
            )
        published = paper.loc[paper.dataset.eq(dataset) & paper.group.eq(group)]
        best_rmse = float(published.loc[published.metric.eq("RMSE"), "converted_value"].min())
        best_mape = float(published.loc[published.metric.eq("MAPE"), "converted_value"].min())
        result.update(table_min_rmse=best_rmse, table_min_mape=best_mape)
        compare_with_table(result, evaluation.target.to_numpy(), values)
        (folder / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        completed.append(result)
        pd.DataFrame(completed).to_csv(base / "metrics.csv", index=False)
        print(f"{dataset} {group} {best['model']} {best['view']} "
              f"macro RMSE={result['macro_rmse']:.4f} MAPE={result['macro_mape']:.4f}", flush=True)
    pd.DataFrame(completed).to_csv(base / "metrics.csv", index=False)


def run_raw_control():
    base = OUT / "challengers"
    reader = make_reader()
    rows = []
    with threadpool_limits(limits=4):
        for dataset, number, group, nominal in COHORTS:
            folder = base / (f"{dataset}_B{number+1}" if number is not None else dataset)
            validation = pd.read_csv(folder / "validation.csv")
            best = choose(validation.loc[validation.view.eq("raw")]).iloc[0]
            train, test = cell_files(dataset, number, group)
            dev, train_views = inputs(reader, train, nominal)
            fit = fit_model(best.model, train_views["raw"], dev.target.to_numpy(), np.arange(len(dev)))
            evaluation, test_views = inputs(reader, test, nominal)
            scores = filtered(evaluation, fit.predict(test_views["raw"]), int(best.window), int(best.order))
            rows.append(dict(dataset=dataset, group=group, model=best.model, window=best.window,
                             order=best.order, **aggregate(evaluation, scores),
                             **author_metric_audit(dataset, evaluation.target.to_numpy(), scores)))
            print(f"{dataset} {group} raw-only macro RMSE={rows[-1]['macro_rmse']:.4f} "
                  f"MAPE={rows[-1]['macro_mape']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(base / "no_full_cell_scaling.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-control", action="store_true", help="Refit with raw telemetry features only.")
    if parser.parse_args().raw_control:
        run_raw_control()
    else:
        run()


if __name__ == "__main__":
    main()
