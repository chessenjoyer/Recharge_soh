"""Compare all 110 regular PINN4SOH archive predictions on measured SoH and identified cells."""

import argparse
import ast
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from soh.constants import AUTHOR_REFIT_COMMITS, PROCESSED_RESULTS, TABLE71_BLENDS_NAMES
from soh.cycle_data import verify_commit


def paths_from_log(contents):
    lines = contents.decode("utf-8-sig").splitlines()
    groups = [[s.replace("\\", "/").split("data/", 1)[1] for s in ast.literal_eval(lines[i + 1])]
              for i, line in enumerate(lines[:-1]) if line.strip() == "data path:"]
    if len(groups) < 2 or any(paths != groups[i % 2] for i, paths in enumerate(groups)):
        raise ValueError("Unknown or conflicting membership in Wang's log")
    return groups[:2]


def scores(cells, target, forecast):
    error = forecast.astype(float) - target
    frame = pd.DataFrame({"cell": cells, "square": error**2, "ape": abs(error/target)})
    by_cell = frame.groupby("cell")[["square", "ape"]].mean()
    return 100 * np.sqrt(by_cell.square).mean(), 100 * by_cell.ape.mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Wang PINN4SOH checkout")
    parser.add_argument("--refit", required=True, type=Path, help="Fresh ReCharge Liu refit output")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    verify_commit(args.source, AUTHOR_REFIT_COMMITS["wang"])
    base = args.source / "results/Ours"
    folds = json.loads((PROCESSED_RESULTS / "full_history/folds.json").read_bytes())
    recharge = pd.read_csv(args.refit / "liu_test_predictions.csv", dtype={"target": np.float32})
    runs = []
    for group in TABLE71_BLENDS_NAMES:
        dataset, _, suffix = group.partition("_B")
        batch = int(suffix) - 1 if suffix else None
        prefix = f"{dataset} results/" + (f"{batch}-{batch}/" if suffix else "")
        data = recharge[recharge.label.eq(group)]
        reference = {cell: rows.sort_values("cycle") for cell, rows in data.groupby("cell")}
        archive, = base.glob(f"{dataset}*.zip")
        with ZipFile(archive) as source:
            for experiment in range(1, 11):
                directory = f"{prefix}Experiment{experiment}/"
                train, test = paths_from_log(source.read(directory + "logging.txt"))
                if (set(train) != set(folds[group]["validation_folds"]) or set(test) != set(reference)
                        or len(test) != len(set(test)) or len(train) != len(set(train))):
                    raise ValueError(f"Author split differs: {group}, experiment {experiment}")
                ordered = pd.concat([reference[cell] for cell in test], ignore_index=True)
                target, prediction = [np.load(BytesIO(source.read(directory + name)), allow_pickle=False).ravel()
                                      for name in ("true_label.npy", "pred_label.npy")]
                np.testing.assert_array_equal(target, ordered.target.to_numpy())
                if len(prediction) != len(target) or not np.isfinite(prediction).all() or (target <= 0).any():
                    raise ValueError(f"Invalid predictions: {group}, experiment {experiment}")
                rmse, mape = scores(ordered.cell, target, prediction)
                model_rmse, model_mape = scores(ordered.cell, target, ordered.recharge.to_numpy())
                runs.append(dict(group=group, experiment=experiment, cells=len(test), rows=len(target),
                                 wang_rmse_pp=rmse, wang_mape_pct=mape,
                                 recharge_rmse_pp=model_rmse, recharge_mape_pct=model_mape))
    results = pd.DataFrame(runs)
    results["recharge_lower_on_both"] = ((results.recharge_rmse_pp < results.wang_rmse_pp)
                                         & (results.recharge_mape_pct < results.wang_mape_pct))
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "wang_archive_runs.csv", index=False)
    summarize_runs(results).to_csv(args.output / "wang_archive.csv")


def summarize_runs(results):
    summary = results.groupby("group", sort=False).agg(
        experiments=("experiment", "size"), test_cells=("cells", "first"), matched_rows=("rows", "first"),
        wang_rmse_pp=("wang_rmse_pp", "mean"), wang_rmse_sd_pp=("wang_rmse_pp", "std"),
        wang_mape_pct=("wang_mape_pct", "mean"), wang_mape_sd_pct=("wang_mape_pct", "std"),
        recharge_rmse_pp=("recharge_rmse_pp", "first"), recharge_mape_pct=("recharge_mape_pct", "first"),
        recharge_lower_on_both_runs=("recharge_lower_on_both", "sum"),
    )
    summary["rmse_gain_pct"] = 100 * (1 - summary.recharge_rmse_pp / summary.wang_rmse_pp)
    summary["mape_gain_pct"] = 100 * (1 - summary.recharge_mape_pct / summary.wang_mape_pct)
    return summary


if __name__ == "__main__":
    main()
