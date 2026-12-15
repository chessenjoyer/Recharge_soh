"""Evaluate ten independent fits on the PIKAN MIT split."""

import argparse
from dataclasses import asdict
import json

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from soh.liu.pikan_table71 import aggregate, author_metric_audit, cell_files, read_profile
from soh.xjtu.xjtu_b1_cellwise_upgrade import filtered
from soh.liu.pikan_table71_challengers import choose, estimator, inputs, make_reader
from soh.constants import (
    LIU_OUT as TABLE,
    MIT_CONFIRM_FILTERS as FILTERS,
    MIT_CONFIRM_GRID as GRID,
    MIT_CONFIRM_KEYS as KEYS,
    MIT_CONFIRM_OUT as OUT,
    MIT_CONFIRM_SEEDS as SEEDS,
    MIT_CONFIRM_SIGNALS as SIGNALS,
    TABLE71_CHALLENGERS_MAX_FIT_ROWS as MAX_FIT_ROWS,
)


def divide(a, b):
    return a.div(b.where(b > 1e-12))


def feature_views(x):
    """The sequence contains observed descriptors through the current cycle."""
    age = np.arange(len(x))
    smooth = x.ewm(span=7, adjust=False).mean()
    initial = x.expanding().mean().iloc[np.minimum(age, 4)].set_axis(x.index)
    base = pd.concat([
        x, pd.DataFrame({"cycle": age, "sqrt_cycle": np.sqrt(age + 1)}, index=x.index),
        smooth.add_prefix("short_"), (smooth - x.iloc[0]).add_prefix("from_first_"),
    ], axis=1)
    q = x["CC Q"] + x["CV Q"]
    t = x["CC charge time"] + x["CV charge time"]
    derived = pd.DataFrame({
        "charge_sum": q,
        "charge_time_sum": t,
        "charge_cv_share": divide(x["CV Q"], q),
        "time_cv_share": divide(x["CV charge time"], t),
        "cc_charge_rate": divide(3600 * x["CC Q"], x["CC charge time"]),
        "cv_charge_rate": divide(3600 * x["CV Q"], x["CV charge time"]),
    }, index=x.index)
    physical = pd.concat([base, derived, (smooth[list(SIGNALS)] - initial[list(SIGNALS)]).add_prefix("from_initial_")],
                         axis=1)
    sub = pd.concat([x[list(SIGNALS)], derived[["charge_sum", "charge_cv_share", "time_cv_share"]]], axis=1)
    mid = sub.ewm(span=31, adjust=False).mean()
    long_history = pd.concat([physical, mid.add_prefix("mid_"),
                              (mid - mid.shift(12)).add_prefix("delta12_"),
                              (sub.ewm(span=7, adjust=False).mean() - mid).add_prefix("short_minus_mid_")],
                             axis=1)
    return {"baseline": base, "physical": physical, "long_history": long_history}


def load(paths, reader, nominal_capacity=1.1):
    metadata, matrices, matched = [], [], []
    for path in paths:
        _, match = read_profile(reader, path, nominal_capacity)
        csv = pd.read_csv(path)
        label = csv.pop("capacity").to_numpy(dtype=float) / nominal_capacity
        signals = csv.replace([np.inf, -np.inf], np.nan)
        cell, = match.cell.unique()
        observable = signals.notna().any(axis=1).to_numpy()
        valid = np.isfinite(label) & (label > 0) & observable
        df = pd.DataFrame(dict(cell=cell, cycle=np.arange(len(csv)), target=label.astype(np.float32)))
        metadata.append(df.loc[valid])
        matrices.append({name: values.loc[valid] for name, values in feature_views(signals).items()})
        matched.append(match)
    meta = pd.concat(metadata, ignore_index=True)
    names = matrices[0]
    features = {name: pd.concat([item[name] for item in matrices], ignore_index=True).astype(np.float32) for name in names}
    return meta, features, pd.concat(matched, ignore_index=True)


def fit(config, seed, x, data, train):
    subset = data.iloc[train]
    weights = None
    if config.weight_by_cell:
        count = subset.groupby("cell").cell.transform("size").to_numpy()
        weights = 1 / np.sqrt(count) / np.clip(subset.target.to_numpy(), .5, 1.2)
        weights /= weights.mean()
    model = CatBoostRegressor(
        task_type="GPU", thread_count=4, iterations=config.iterations, depth=config.depth, learning_rate=.045,
        l2_leaf_reg=5, random_seed=seed, loss_function="RMSE", bootstrap_type="Bayesian",
        bagging_temperature=.75, verbose=False, allow_writing_files=False,
    )
    return model.fit(x.iloc[train], subset.target.to_numpy(), sample_weight=weights)


def held_out_order(full, requested):
    index = pd.MultiIndex.from_frame(full[KEYS])
    query = pd.MultiIndex.from_frame(requested[KEYS])
    result = index.get_indexer(query)
    if (result < 0).any():
        raise ValueError("A reference cycle is absent from the unfiltered test evaluation")
    np.testing.assert_array_equal(full.target.to_numpy()[result], requested.target.to_numpy(dtype=np.float32))
    return result


def validate(train, views):
    folds = list(GroupKFold(n_splits=3).split(train, groups=train.cell))
    trials = []
    for idx, config in enumerate(GRID):
        pred = np.empty(len(train))
        x = views[config.features]
        for ti, vi in folds:
            pred[vi] = fit(config, 42, x, train, ti).predict(x.iloc[vi])
        for window, order in FILTERS:
            y = filtered(train, pred, window, order)
            trials.append(dict(candidate=idx, **asdict(config), window=window, order=order, **aggregate(train, y)))
        print(f"Validation {idx+1}/{len(GRID)} {config.features}, depth {config.depth}, "
              f"{config.iterations} trees", flush=True)
    validation = pd.DataFrame(trials)
    scores = validation[["macro_rmse", "macro_mape"]]
    relative = scores / scores.min()
    ranked = validation.assign(joint_ratio=relative.max(axis=1), joint_mean=relative.mean(axis=1))
    ranked = ranked.sort_values(["joint_ratio", "joint_mean", "window", "iterations"])
    return ranked, [train.cell.iloc[vi].unique().tolist() for _, vi in folds]


def bootstrap_cells(meta, references, predictions):
    truth = meta.target.to_numpy()
    groups = list(meta.groupby("cell", sort=False).indices.values())
    stats = np.stack([
        [[np.sqrt(np.mean((values[i] - truth[i]) ** 2)) * 100,
          np.mean(abs((values[i] - truth[i]) / truth[i])) * 100] for i in groups]
        for values in [*references, *predictions]
    ])
    n = len(references)
    paired = stats[n:].mean(axis=0) - stats[:n].mean(axis=0)
    draws = np.random.default_rng(2026).integers(0, len(groups), size=(10_000, len(groups)))
    distribution = paired[draws].mean(axis=1)
    return {
        name: {"mean_delta": float(paired[:, j].mean()),
               "lower_95": float(np.quantile(distribution[:, j], .025)),
               "upper_95": float(np.quantile(distribution[:, j], .975))}
        for j, name in enumerate(("macro_rmse", "macro_mape"))
    }


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    reader = make_reader()
    train_paths, test_paths = cell_files("MIT", None, "all")
    train, x, _ = load(train_paths, reader)
    holdout, x_test, matched = load(test_paths, reader)
    prior = pd.read_csv(TABLE / "test_predictions.csv")
    prior = prior.loc[prior.dataset.eq("MIT")].reset_index(drop=True)
    assert matched[KEYS + ["next_cycle"]].equals(prior[KEYS + ["next_cycle"]])
    np.testing.assert_array_equal(matched.target, prior.target.to_numpy(dtype=np.float32))
    at_match = held_out_order(holdout, matched)
    assert train.cell.nunique() == 102 and holdout.cell.nunique() == 23 and len(matched) == 14_170
    assert set(train.cell).isdisjoint(holdout.cell)
    assert len(holdout) > len(matched)
    paper = pd.read_csv(TABLE / "published_workbook_check.csv")
    medium = paper.loc[paper.dataset.eq("MIT") & paper.model.eq("PIKAN (medium)")].set_index("metric")
    thresholds = (100 * medium.loc["RMSE", "workbook_mean"], 100 * medium.loc["MAPE", "workbook_mean"])
    validation, folds = validate(train, x)
    validation.to_csv(OUT / "validation.csv", index=False)
    selected = validation.iloc[0]
    config = GRID[int(selected.candidate)]
    win, order = int(selected.window), int(selected.order)
    manifest = dict(train_cells=train.cell.nunique(), test_cells=holdout.cell.nunique(), train_rows=len(train),
                    test_rows_matched=len(matched), test_rows_full=len(holdout), seeds=list(SEEDS),
                    fold_cells=folds, config=asdict(config), window=win, order=order,
                    reference_metrics=dict(rmse=thresholds[0], mape=thresholds[1]),
                    model_selection="Minimize the worse relative macro RMSE/MAPE on held-out training cells",
                    history="Absolute charge descriptors, no battery-wise full-life scaling; history ends at cycle t")
    (OUT / "selection.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Frozen:", asdict(config), "filter", (win, order), flush=True)

    rows, predictions = [], []
    for seed in SEEDS:
        path = OUT / f"seed_{seed}.cbm"
        model = fit(config, seed, x[config.features], train, np.arange(len(train)))
        model.save_model(str(path))
        forecast = filtered(holdout, model.predict(x_test[config.features]), win, order)
        predictions.append(forecast)
        for scope, meta, yhat in (("matched", matched, forecast[at_match]), ("full", holdout, forecast)):
            row = dict(seed=seed, scope=scope, **aggregate(meta, yhat))
            row.update(author_metric_audit("MIT", meta.target.to_numpy(), yhat))
            rows.append(row)
        print(f"Seed {seed}: author RMSE {rows[-2]['author_rmse']:.4f} MAPE {rows[-2]['author_mape']:.4f}",
              flush=True)

    result = pd.DataFrame(rows)
    result.to_csv(OUT / "metrics_per_seed.csv", index=False)
    overall = result.groupby("scope").agg(
        n=("seed", "size"), macro_rmse=("macro_rmse", "mean"), macro_rmse_sd=("macro_rmse", "std"),
        macro_mape=("macro_mape", "mean"), macro_mape_sd=("macro_mape", "std"),
        author_rmse=("author_rmse", "mean"), author_rmse_sd=("author_rmse", "std"),
        author_mape=("author_mape", "mean"), author_mape_sd=("author_mape", "std"),
    )
    overall.to_csv(OUT / "metrics_summary.csv")
    matched_runs = result.loc[result.scope.eq("matched")]
    paired = bootstrap_cells(matched, [prior.raw.to_numpy()], [p[at_match] for p in predictions])
    audit = dict(seeds_better_on_both=int(((matched_runs.author_rmse < thresholds[0])
                                         & (matched_runs.author_mape < thresholds[1])).sum()),
                 checkpoint_macro=aggregate(matched, prior.raw.to_numpy()), paired_cell_bootstrap=paired)
    (OUT / "comparison.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    with_predictions = holdout.assign(in_paper_evaluation=False)
    with_predictions.loc[at_match, "in_paper_evaluation"] = True
    for seed, estimate in zip(SEEDS, predictions, strict=True):
        with_predictions[f"prediction_{seed}"] = estimate
    with_predictions.to_csv(OUT / "predictions.csv", index=False)
    print(overall.round(6).to_string(), flush=True)
    print("Seeds below both published workbook means:", audit["seeds_better_on_both"], flush=True)


def run_cpu_control(single_cycle=False, full_data=False):
    OUT.mkdir(parents=True, exist_ok=True)
    reader = make_reader()
    train_paths, test_paths = cell_files("MIT", None, "all")
    if full_data:
        train, views, _ = load(train_paths, reader)
        full_test, test_views, test = load(test_paths, reader)
        matching = held_out_order(full_test, test)
        train_x = views["baseline"].iloc[:, :17].to_numpy()
        test_x = test_views["baseline"].iloc[:, :17].to_numpy()
        window, order = 1, 0
        prefix = "single_cycle_full"
    else:
        train, views = inputs(reader, train_paths, 1.1)
        test, test_views = inputs(reader, test_paths, 1.1)
        full_test = test
        matching = np.arange(len(test))
    if single_cycle and not full_data:
        # The first 17 columns are current-cycle descriptors and cycle index.
        train_x, test_x = views["raw"][:, :17], test_views["raw"][:, :17]
        window, order = 1, 0
        prefix = "single_cycle"
    elif not full_data:
        earlier = pd.read_csv(TABLE / "challengers/MIT/validation.csv")
        config = choose(earlier.loc[earlier.view.eq("raw")]).iloc[0]
        train_x, test_x = views["raw"], test_views["raw"]
        window, order = int(config.window), int(config.order)
        prefix = "prior_control"
    assert len(test) == 14_170
    n_fit = len(train) if full_data else min(MAX_FIT_ROWS, len(train))
    train_rows = np.linspace(0, len(train) - 1, n_fit, dtype=int)
    rows, full_rows, row_predictions = [], [], {}
    for seed in SEEDS:
        model = estimator("CatBoost").set_params(random_seed=seed, thread_count=3)
        model.fit(train_x[train_rows], train.target.to_numpy()[train_rows])
        full_p = filtered(full_test, model.predict(test_x), window, order)
        p = full_p[matching]
        row_predictions[f"prediction_{seed}"] = p
        row = dict(seed=seed, **aggregate(test, p), **author_metric_audit("MIT", test.target.to_numpy(), p))
        rows.append(row)
        if full_data:
            full_rows.append(dict(seed=seed, **aggregate(full_test, full_p)))
        print(f"{prefix} seed {seed}: RMSE {row['author_rmse']:.4f}, MAPE {row['author_mape']:.4f}", flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / f"{prefix}_per_seed.csv", index=False)
    if full_data:
        pd.DataFrame(full_rows).to_csv(OUT / "single_cycle_unfiltered_per_seed.csv", index=False)
    test.assign(**row_predictions).to_csv(OUT / f"{prefix}_predictions.csv", index=False)
    print(result[["macro_rmse", "macro_mape", "author_rmse", "author_mape"]].mean().round(6).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--prior-control", action="store_true", help="Repeat the previous raw-feature CatBoost on ten seeds.")
    controls.add_argument("--single-cycle", action="store_true", help="Run the 17-feature current-cycle control.")
    controls.add_argument("--single-cycle-full", action="store_true", help="Run the current-cycle control on all rows.")
    args = parser.parse_args()
    if args.prior_control or args.single_cycle or args.single_cycle_full:
        run_cpu_control(single_cycle=args.single_cycle, full_data=args.single_cycle_full)
    else:
        run()


if __name__ == "__main__":
    main()
