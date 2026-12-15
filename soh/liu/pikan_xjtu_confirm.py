"""Repeat the Table 7.1 comparisons for each of the six XJTU batches."""

import argparse
from dataclasses import asdict
import json

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import LeaveOneGroupOut
from threadpoolctl import threadpool_limits

from soh.liu.pikan_mit_confirm import held_out_order, load
from soh.liu.pikan_table71 import aggregate, author_metric_audit, cell_files
from soh.xjtu.xjtu_b1_cellwise_upgrade import filtered
from soh.liu.pikan_table71_challengers import choose, estimator, inputs, make_reader
from soh.liu.pikan_table71_filters import apply_filter
from soh.constants import (
    LIU_OUT as TABLE,
    LIU_XJTU as XJTU,
    XJTU_CONFIRM_CAUSAL_GRID as CAUSAL_GRID,
    XJTU_CONFIRM_CHARGE_COLUMNS as CHARGE_COLUMNS,
    XJTU_CONFIRM_FILTERS as FILTERS,
    XJTU_CONFIRM_GRID as GRID,
    XJTU_CONFIRM_OUT as OUT,
    XJTU_CONFIRM_SEEDS as SEEDS,
)


def views(reader, paths):
    meta, legacy = inputs(reader, paths, 2.0)
    all_rows, causal, _ = load(paths, reader, 2.0)
    keep = held_out_order(all_rows, meta)
    physical = causal["physical"].iloc[keep]
    result = {
        "raw": legacy["raw"],
        "normalized": legacy["normalized"],
        "physical": physical.to_numpy(),
        "long_history": causal["long_history"].iloc[keep].to_numpy(),
        "charge": physical.loc[:, list(CHARGE_COLUMNS)].to_numpy(),
        "hybrid": np.column_stack([legacy["normalized"], physical.to_numpy()]),
    }
    return meta, result


def build(setup, seed):
    if setup.name == "ExtraTrees":
        return ExtraTreesRegressor(n_estimators=240, min_samples_leaf=2, max_features=.8,
                                   random_state=seed, n_jobs=3)
    return CatBoostRegressor(
        iterations=450, depth=setup.depth, learning_rate=.045, l2_leaf_reg=5,
        random_seed=seed, verbose=False, allow_writing_files=False, thread_count=3,
    )


def tune(train, x, grid=GRID):
    y = train.target.to_numpy()
    folds = list(LeaveOneGroupOut().split(train, groups=train.cell))
    trials = []
    for i, setup in enumerate(grid):
        values = x[setup.view]
        forecast = np.empty(len(y))
        for ti, vi in folds:
            fitted = build(setup, 42).fit(values[ti], y[ti])
            forecast[vi] = fitted.predict(values[vi])
        for policy in FILTERS:
            quality = aggregate(train, apply_filter(train, forecast, policy))
            trials.append(dict(i=i, **asdict(setup), policy=policy, **quality))
    result = pd.DataFrame(trials)
    metrics = result[["macro_rmse", "macro_mape"]]
    relative = metrics / metrics.min()
    return result.assign(joint_ratio=relative.max(axis=1), joint_mean=relative.mean(axis=1)).sort_values(
        ["joint_ratio", "joint_mean", "i", "policy"]
    )


def references(group, paper, workbook):
    subset = paper.loc[paper.dataset.eq("XJTU") & paper.group.eq(group)]
    rows = workbook.loc[workbook.dataset.eq("XJTU") & workbook.group.eq(group)]
    result = {}
    for metric in ("RMSE", "MAPE"):
        key = metric.lower()
        pub = subset.loc[subset.metric.eq(metric), "converted_value"].min()
        exact = (rows.loc[rows.metric.eq(metric), "workbook_mean"] * 100).min()
        result[f"table_{key}"] = float(pub)
        result[f"workbook_{key}"] = float(exact)
    return result


def run_batch(index, group, reader, archived, paper, workbook):
    folder = OUT / f"B{index+1}"
    folder.mkdir(parents=True, exist_ok=True)
    train_files, test_files = cell_files("XJTU", index, group)
    train, x = views(reader, train_files)
    validation = tune(train, x)
    validation.to_csv(folder / "validation.csv", index=False)
    winner = validation.iloc[0].to_dict()
    config = GRID[int(winner["i"])]
    prior_grid = pd.read_csv(TABLE / f"challengers/XJTU_B{index+1}/validation.csv")
    raw_setup = choose(prior_grid.loc[prior_grid.view.eq("raw")]).iloc[0]
    thresholds = references(group, paper, workbook)
    note = dict(
        batch=index + 1, group=group, winner=winner, thresholds=thresholds,
        source_training_cells=train.cell.unique().tolist(),
        legacy_raw_filter=[int(raw_setup.window), int(raw_setup.order)],
        validation="leave one training cell out; minimized the worse relative gap to each CV minimum",
    )
    (folder / "selection.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    print(f"XJTU B{index+1} {group}: OOF selected {config.name} {config.view} "
          f"with {winner['policy']}, CV {winner['macro_rmse']:.4f}/{winner['macro_mape']:.4f}", flush=True)

    test, test_x = views(reader, test_files)
    previous = archived.loc[archived.group.eq(group)].reset_index(drop=True)
    keys = ["cell", "cycle", "next_cycle"]
    assert test[keys].equals(previous[keys])
    np.testing.assert_array_equal(test.target.to_numpy(), previous.target.to_numpy(dtype=np.float32))
    assert not set(train.cell) & set(test.cell)
    t = test.target.to_numpy()
    y = train.target.to_numpy()
    rows = []
    predictions = dict(pikan_checkpoint=previous.raw, pikan_ema=previous.joint_filter)
    for seed in SEEDS:
        candidate_model = build(config, seed).fit(x[config.view], y)
        tuned = candidate_model.predict(test_x[config.view])
        tuned = apply_filter(test, tuned, winner["policy"])
        comparison_model = estimator("CatBoost").set_params(random_seed=seed, thread_count=3)
        control = comparison_model.fit(x["raw"], y).predict(test_x["raw"])
        control = filtered(test, control, int(raw_setup.window), int(raw_setup.order))
        for name, values in (("validation_selected", tuned), ("previous_raw_catboost", control)):
            predictions[f"{name}_{seed}"] = values
            local = {**aggregate(test, values), **author_metric_audit("XJTU", t, values)}
            row = dict(batch=index + 1, group=group, test_cells=test.cell.nunique(), test_rows=len(test),
                       method=name, seed=seed, **thresholds, **local)
            for key in ("table", "workbook"):
                row[f"both_below_{key}"] = row["author_rmse"] < row[f"{key}_rmse"] and row["author_mape"] < row[f"{key}_mape"]
            rows.append(row)
    test.assign(**predictions).to_csv(folder / "predictions.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(folder / "metrics_per_seed.csv", index=False)
    return result


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    archive = pd.read_csv(TABLE / "joint_filter_predictions.csv")
    archive = archive.loc[archive.dataset.eq("XJTU")]
    paper = pd.read_csv(TABLE / "published_table71.csv")
    workbook = pd.read_csv(TABLE / "published_workbook_check.csv")
    reader = make_reader()
    completed = []
    with threadpool_limits(limits=3):
        for i, group in enumerate(XJTU):
            done = OUT / f"B{i+1}/metrics_per_seed.csv"
            data = pd.read_csv(done) if done.exists() else run_batch(i, group, reader, archive, paper, workbook)
            assert len(data) == 20 and data.groupby("method").seed.nunique().eq(10).all()
            completed.append(data)
            all_runs = pd.concat(completed, ignore_index=True)
            all_runs.to_csv(OUT / "metrics_per_seed.csv", index=False)
            totals = all_runs.groupby(["batch", "group", "method"], as_index=False).agg(
                test_cells=("test_cells", "first"), test_rows=("test_rows", "first"),
                table_rmse=("table_rmse", "first"), table_mape=("table_mape", "first"),
                workbook_rmse=("workbook_rmse", "first"), workbook_mape=("workbook_mape", "first"),
                author_rmse=("author_rmse", "mean"), author_mape=("author_mape", "mean"),
                rmse_sd=("author_rmse", "std"), mape_sd=("author_mape", "std"),
                macro_rmse=("macro_rmse", "mean"), macro_mape=("macro_mape", "mean"),
                seeds_both_below_table=("both_below_table", "sum"),
                seeds_both_below_workbook=("both_below_workbook", "sum"),
            )
            totals.to_csv(OUT / "summary.csv", index=False)
            print(totals.loc[totals.batch.eq(i+1), ["batch", "method", "author_rmse", "author_mape",
                                                    "seeds_both_below_table"]].round(5).to_string(index=False),
                  flush=True)


def causal_views(features):
    values = {name: frame.to_numpy() for name, frame in features.items()}
    values["charge"] = features["physical"].loc[:, list(CHARGE_COLUMNS)].to_numpy()
    return values


def audit_full_history():
    """Evaluate XJTU batches B3 and B5 without the three-sigma filter at inference."""
    reader = make_reader()
    paper = pd.read_csv(TABLE / "published_table71.csv")
    workbook = pd.read_csv(TABLE / "published_workbook_check.csv")
    archive = pd.read_csv(TABLE / "test_predictions.csv")
    archive = archive.loc[archive.dataset.eq("XJTU")]
    records = []
    with threadpool_limits(limits=3):
        for index in (2, 4):
            group = XJTU[index]
            dest = OUT / f"causal_B{index+1}"
            dest.mkdir(parents=True, exist_ok=True)
            train_paths, test_paths = cell_files("XJTU", index, group)
            train, train_features, _ = load(train_paths, reader, 2.0)
            x = causal_views(train_features)
            validation = tune(train, x, CAUSAL_GRID)
            winner = validation.iloc[0].to_dict()
            setup = CAUSAL_GRID[int(winner["i"])]
            validation.to_csv(dest / "validation.csv", index=False)
            (dest / "selection.json").write_text(json.dumps(winner, indent=2), encoding="utf-8")
            print(f"All cycles XJTU B{index+1}: selected {setup.view} {winner['policy']}", flush=True)
            test, features, matched = load(test_paths, reader, 2.0)
            selected = held_out_order(test, matched)
            reference = archive.loc[archive.group.eq(group)].reset_index(drop=True)
            assert matched[["cell", "cycle", "next_cycle"]].equals(reference[["cell", "cycle", "next_cycle"]])
            np.testing.assert_array_equal(matched.target, reference.target.to_numpy(dtype=np.float32))
            x_test = causal_views(features)
            estimates = {}
            truth = matched.target.to_numpy()
            thresholds = references(group, paper, workbook)
            for seed in SEEDS:
                model = build(setup, seed).fit(x[setup.view], train.target.to_numpy())
                p = apply_filter(test, model.predict(x_test[setup.view]), winner["policy"])
                estimates[f"seed_{seed}"] = p
                held = p[selected]
                restored = author_metric_audit("XJTU", truth, held)
                for scope, frame, scores in (("full", test, p), ("matched", matched, held)):
                    records.append(dict(
                        batch=index + 1, group=group, scope=scope, seed=seed, rows=len(frame),
                        **aggregate(frame, scores),
                        **(restored if scope == "matched" else {}),
                        **(dict(both_below_table=restored["author_rmse"] < thresholds["table_rmse"]
                            and restored["author_mape"] < thresholds["table_mape"]) if scope == "matched" else {}),
                    ))
            test.assign(in_article_slice=test.index.isin(selected), **estimates).to_csv(dest / "predictions.csv", index=False)
            pd.DataFrame(records).to_csv(OUT / "causal_metrics_per_seed.csv", index=False)
            print(pd.DataFrame(records).loc[lambda d: d.batch.eq(index+1)].groupby("scope")[
                ["macro_rmse", "macro_mape", "author_rmse", "author_mape"]].mean().round(5).to_string(),
                flush=True)


def repeat_fixed_raw_all_cycles(single_cycle=False):
    """Refit CatBoost on unfiltered cycles, optionally restricting input to the current cycle."""
    reader = make_reader()
    paper = pd.read_csv(TABLE / "published_table71.csv")
    workbook = pd.read_csv(TABLE / "published_workbook_check.csv")
    results = []
    for batch in ((5,) if single_cycle else (3, 5)):
        group = XJTU[batch - 1]
        train_paths, test_paths = cell_files("XJTU", batch - 1, group)
        train, train_features, _ = load(train_paths, reader, 2.0)
        test, test_features, matched = load(test_paths, reader, 2.0)
        match = held_out_order(test, matched)
        old = pd.read_csv(TABLE / f"challengers/XJTU_B{batch}/validation.csv")
        best = choose(old.loc[old.view.eq("raw")]).iloc[0]
        thresholds = references(group, paper, workbook)
        train_x, test_x = train_features["baseline"], test_features["baseline"]
        if single_cycle:
            # Sixteen absolute charge descriptors plus the current index.
            train_x, test_x = train_x.iloc[:, :17], test_x.iloc[:, :17]
        window, order = (1, 0) if single_cycle else (int(best.window), int(best.order))
        for seed in SEEDS:
            model = estimator("CatBoost").set_params(random_seed=seed, thread_count=3)
            model.fit(train_x, train.target.to_numpy())
            p = filtered(test, model.predict(test_x), window, order)
            historical = author_metric_audit("XJTU", matched.target.to_numpy(), p[match])
            for scope, frame, scores in (("matched", matched, p[match]), ("full", test, p)):
                results.append(dict(
                    batch=batch, group=group, seed=seed, scope=scope, rows=len(frame), **aggregate(frame, scores),
                    **(historical if scope == "matched" else {}),
                    **(dict(both_below_table=historical["author_rmse"] < thresholds["table_rmse"]
                        and historical["author_mape"] < thresholds["table_mape"]) if scope == "matched" else {}),
                ))
        result = pd.DataFrame(results)
        name = "single_cycle_B5.csv" if single_cycle else "fixed_raw_all_cycles.csv"
        result.to_csv(OUT / name, index=False)
        print(result.loc[result.batch.eq(batch)].groupby("scope")[
            ["macro_rmse", "macro_mape", "author_rmse", "author_mape"]].mean().round(5).to_string(),
            flush=True)


def repeat_frozen_benchmark():
    """Evaluate the selected CatBoost and filter on all six batches."""
    reader = make_reader()
    paper = pd.read_csv(TABLE / "published_table71.csv")
    workbook = pd.read_csv(TABLE / "published_workbook_check.csv")
    archive = pd.read_csv(TABLE / "test_predictions.csv")
    all_rows = []
    for i, group in enumerate(XJTU):
        existing = OUT / f"B{i+1}/metrics_per_seed.csv"
        if existing.exists():
            rows = pd.read_csv(existing).loc[lambda f: f.method.eq("previous_raw_catboost")]
            all_rows.extend(rows.to_dict("records"))
            continue
        train_paths, test_paths = cell_files("XJTU", i, group)
        train, train_features = inputs(reader, train_paths, 2.0)
        test, test_features = inputs(reader, test_paths, 2.0)
        old = pd.read_csv(TABLE / f"challengers/XJTU_B{i+1}/validation.csv")
        choice = choose(old.loc[old.view.eq("raw")]).iloc[0]
        ref = archive.loc[archive.dataset.eq("XJTU") & archive.group.eq(group)].reset_index(drop=True)
        assert test[["cell", "cycle", "next_cycle"]].equals(ref[["cell", "cycle", "next_cycle"]])
        t = test.target.to_numpy()
        np.testing.assert_array_equal(t, ref.target.to_numpy(dtype=np.float32))
        thresholds = references(group, paper, workbook)
        for seed in SEEDS:
            model = estimator("CatBoost").set_params(random_seed=seed, thread_count=3)
            model.fit(train_features["raw"], train.target.to_numpy())
            p = filtered(test, model.predict(test_features["raw"]), int(choice.window), int(choice.order))
            review = author_metric_audit("XJTU", t, p)
            all_rows.append(dict(
                batch=i+1, group=group, method="previous_raw_catboost", test_cells=test.cell.nunique(),
                test_rows=len(test), seed=seed, **thresholds, **aggregate(test, p), **review,
                both_below_table=review["author_rmse"] < thresholds["table_rmse"]
                and review["author_mape"] < thresholds["table_mape"],
                both_below_workbook=review["author_rmse"] < thresholds["workbook_rmse"]
                and review["author_mape"] < thresholds["workbook_mape"],
            ))
        print(f"Fixed XJTU B{i+1} {group} completed", flush=True)
    result = pd.DataFrame(all_rows)
    result.to_csv(OUT / "frozen_raw_per_seed.csv", index=False)
    summary = result.groupby(["batch", "group"], as_index=False).agg(
        test_cells=("test_cells", "first"), test_rows=("test_rows", "first"),
        table_rmse=("table_rmse", "first"), table_mape=("table_mape", "first"),
        author_rmse=("author_rmse", "mean"), author_mape=("author_mape", "mean"),
        rmse_sd=("author_rmse", "std"), mape_sd=("author_mape", "std"),
        seeds_both_below_table=("both_below_table", "sum"),
        seeds_both_below_workbook=("both_below_workbook", "sum"),
    )
    summary.to_csv(OUT / "frozen_raw_summary.csv", index=False)
    print(summary.round(5).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--all-cycles", action="store_true", help="Audit XJTU B3 and B5 without label-based filtering.")
    modes.add_argument("--fixed-all-cycles", action="store_true", help="Repeat the earlier raw model on all cycles.")
    modes.add_argument("--single-cycle-b5", action="store_true", help="Run the current-cycle control for B5.")
    modes.add_argument("--repeat-raw", action="store_true", help="Repeat the earlier raw model on the six author splits.")
    modes.add_argument("--retune", action="store_true", help="Run the larger leave-one-cell-out model search.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.all_cycles:
        audit_full_history()
    elif args.fixed_all_cycles:
        repeat_fixed_raw_all_cycles()
    elif args.single_cycle_b5:
        repeat_fixed_raw_all_cycles(single_cycle=True)
    elif args.retune:
        run()
    else:
        repeat_frozen_benchmark()


if __name__ == "__main__":
    main()
