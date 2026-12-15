"""Compare fresh author networks to ReCharge using explicit cell/cycle keys."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from soh.constants import AUTHOR_REFIT_COMMITS, DEFAULT_SEED, PGKAN_DATASETS, TABLE71_BLENDS_NAMES, PROCESSED_RESULTS
from soh.liu.pikan_table71 import author_metric_audit


def paired_scores(author, run, forecast, folds):
    group = run["group"]
    groups = [name for name in folds if name == group or name.startswith(group + "_B")]
    if not groups:
        raise ValueError(f"Unknown group {group}")
    reference = forecast[forecast.label.isin(groups)]
    dev = set().union(*(folds[name]["validation_folds"] for name in groups))
    test = set().union(*(folds[name]["test_cells"] for name in groups))
    if dev & test:
        raise ValueError(f"Cross-batch development/test overlap in {groups}")
    frame = author.merge(reference, on=["cell", "cycle"], how="outer",
                         suffixes=("_author", "_liu"), validate="one_to_one", indicator=True)
    shared = frame.loc[frame._merge.eq("both")].copy()
    target_delta_pp = 100 * (shared.target_author - shared.target_liu).abs().max()
    row = dict(author=run["author"], group=group, seed=run["seed"], test_cells=len(run["test_cells"]),
               author_rows=len(author), recharge_rows=len(reference), common_rows=len(shared),
               dev_cell_differences=len(dev.symmetric_difference(run["development_cells"])),
               test_cell_differences=len(test.symmetric_difference(run["test_cells"])),
               max_target_difference_pp=target_delta_pp)
    # Allow for rounding in the source files and score both forecasts against Liu's labels.
    row["paired"] = bool(not row["dev_cell_differences"] and not row["test_cell_differences"]
                         and len(shared) == len(author) == len(reference) and target_delta_pp <= 0.000025)
    if row["paired"]:
        forecasts = (("prediction", "author"), ("recharge", "recharge"))
        for series, prefix in forecasts:
            error = shared[series].astype(float) - shared.target_liu
            by_cell = shared.assign(square=error**2, ape=abs(error / shared.target_liu)).groupby("cell")
            row[f"{prefix}_rmse_pp"] = 100 * np.sqrt(by_cell.square.mean()).mean()
            row[f"{prefix}_mape_pct"] = 100 * by_cell.ape.mean().mean()
        for unit, tag in [("rmse_pp", "rmse_gain_pct"), ("mape_pct", "mape_gain_pct")]:
            baseline = row["author_" + unit]
            row[tag] = 100 * (1 - row["recharge_" + unit] / baseline) if baseline > 0 else np.nan
        if run["author"] == "liu":
            # Liu's metric uses jumps in the target to detect cell boundaries.
            order = reference[["cell", "cycle"]].merge(shared, validate="one_to_one", on=["cell", "cycle"])
            for series, prefix in forecasts:
                metric = author_metric_audit(group.split("_")[0], order.target_liu.to_numpy(np.float32),
                                             order[series].to_numpy())
                row[f"{prefix}_liu_formula_rmse_pp"] = metric["author_rmse"]
                row[f"{prefix}_liu_formula_mape_pct"] = metric["author_mape"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True,
                        help="Directories containing runs, or specific metrics.json files from the fixed protocol")
    parser.add_argument("--refit", type=Path, required=True, help="Fresh Liu release refit output")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--partial", action="store_true", help="Write *.partial.csv for completed jobs only")
    args = parser.parse_args()
    folds = json.loads((PROCESSED_RESULTS / "full_history/folds.json").read_bytes())
    forecast = pd.read_csv(args.refit / "liu_test_predictions.csv",
                           usecols=["label", "cell", "cycle", "target", "recharge"], dtype={"target": np.float32})
    paper = pd.read_csv(args.refit / "liu_author/published_table71.csv")
    paper = paper.loc[paper.model.eq("PIKAN (ours)")].copy()
    paper["label"] = [d if pd.isna(b) else f"{d}_B{int(b)}" for d, b in zip(paper.dataset, paper.batch)]
    published = paper.pivot(index="label", columns="metric", values="converted_value")
    metrics, paired, seen = [], [], set()
    for root in args.runs:
        if root.is_file() and root.name != "metrics.json":
            raise ValueError(f"Expected a run directory or metrics.json, received {root}")
        paths = [root] if root.is_file() else sorted(root.glob(f"*/*/seed_{args.seed}/metrics.json"))
        for path in paths:
            row = json.loads(path.read_bytes())
            key = (row["author"], row["group"])
            if key in seen:
                raise ValueError(f"Duplicate run {key}")
            seen.add(key)
            run = json.loads((path.parent / "protocol.json").read_bytes())
            if run["commit"] != AUTHOR_REFIT_COMMITS[row["author"]] or run["seed"] != args.seed or row["seed"] != args.seed:
                raise ValueError(f"Unexpected protocol at {path}")
            record = pd.read_csv(path.parent / "predictions.csv.gz", dtype={"target": np.float32, "prediction": np.float32})
            if len(record) != row["test_pairs"] or record.cell.nunique() != row["test_cells"]:
                raise ValueError(f"Prediction coverage differs for {key}")
            metrics.append(dict(**row, test_nominal_ah=run["test_nominal_capacity"],
                                development_cells=len(run["development_cells"]), train_pairs=run["train_pairs"],
                                valid_pairs=run["valid_pairs"], device=run["device"], commit=run["commit"]))
            comparison = paired_scores(record, run, forecast, folds)
            if row["author"] == "liu":
                entry = published.loc[row["group"]]
                comparison.update(paper_pikan_rmse_pp=entry.RMSE, paper_pikan_mape_pct=entry.MAPE)
            paired.append(comparison)
    expected = {(method, group) for method in AUTHOR_REFIT_COMMITS
                for group in (PGKAN_DATASETS if method == "pgkan" else TABLE71_BLENDS_NAMES)}
    if seen - expected or (seen != expected and not args.partial):
        raise ValueError(f"Missing {sorted(expected - seen)}, unexpected {sorted(seen - expected)}")
    if not seen:
        raise ValueError("No completed metrics to summarize")
    args.output.mkdir(parents=True, exist_ok=True)
    suffix = ".partial.csv" if args.partial else ".csv"
    pd.DataFrame(metrics).sort_values(["author", "group"]).to_csv(args.output / ("metrics" + suffix), index=False)
    pd.DataFrame(paired).sort_values(["author", "group"]).to_csv(args.output / ("paired" + suffix), index=False)


if __name__ == "__main__":
    main()
