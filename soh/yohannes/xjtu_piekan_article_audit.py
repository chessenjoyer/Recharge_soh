"""Reconcile published PI-EKAN numbers with XJTU prediction archives."""

import ast
import json
import re

import numpy as np
import pandas as pd

from soh.yohannes.xjtu_piekan_matched_benchmark import inputs
from soh.constants import (
    XJTU_PIEKAN_ARTICLE_AUDIT_OUT as OUT,
    XJTU_PIEKAN_ARTICLE_AUDIT_REFERENCE as REFERENCE,
    XJTU_PIEKAN_MATCHED_BENCHMARK_ARCHIVE as ARCHIVE,
    XJTU_PIEKAN_MATCHED_BENCHMARK_AUTHOR as AUTHOR,
)


def target_for_window(data, frame, length):
    last_targets = data["test"].dataset.tensors[3].numpy().ravel()
    tail = frame.groupby("cell", sort=False).tail(1).copy()
    tail["target"] = last_targets[tail.index]
    # The last endpoint has no x1 row in the published paired test.
    tail["cycle"] = np.nan
    order = {cell: i for i, cell in enumerate(data["test_cells"])}
    full = pd.concat((frame, tail), ignore_index=True).assign(cell_order=lambda d: d.cell.map(order))
    full = full.sort_values(["cell_order", "cycle"]).drop(columns="cell_order")
    return full.loc[full.groupby("cell", sort=False).cumcount() >= length].reset_index(drop=True)


def recorded_roles(text):
    pattern = r"(TRAIN|VAL|VALIDATION|TEST) +cells *\(\d+\):[ \t]*(\[[^\r\n]*\]|(?:\r?\n[ \t]+[\w.-]+)+)"
    return {("VAL" if role == "VALIDATION" else role): (
        ast.literal_eval(value) if value.startswith("[") else value.split()
    ) for role, value in re.findall(pattern, text)}


def run(*, author=AUTHOR, output=OUT):
    archive = author / ARCHIVE.relative_to(AUTHOR)
    output.mkdir(parents=True, exist_ok=True)
    data, _, _, _, meta = inputs(author=author)
    baseline = archive.parents[1] / "Baseline"
    scores, audits = [], []
    for model, source in REFERENCE.items():
        parent = archive if model == "PI-EKAN" else baseline / source / "NCM"
        for run_id in range(1, 11):
            exp = parent / f"Experiment_{run_id}"
            target = np.load(exp / "true_label.npy", allow_pickle=False).ravel().astype(float)
            pred = np.load(exp / "pred_label.npy", allow_pickle=False).ravel().astype(float)
            if not (len(target) == len(pred) and np.isfinite(pred).all() and (target > 0).all()):
                raise ValueError(f"Invalid prediction archive for {model}, run {run_id}")
            logs = [(exp / name).read_text(encoding="utf-8", errors="replace")
                    for name in ("cell_assignment.txt", "logs", "experiment_summary.txt") if (exp / name).is_file()]
            roles = next((roles for content in logs if (roles := recorded_roles(content))), {})
            same_test_cells = roles.get("TEST") == data["test_cells"]
            same_fit_cells = set(roles.get("TRAIN", [])) == set(data["train_cells"]) and (
                set(roles.get("VAL", [])) == set(data["val_cells"]))
            comp_path = exp / "computational_summary.txt"
            same_documented_roles = None
            if comp_path.is_file():
                summary_log = comp_path.read_text(encoding="utf-8", errors="replace")
                same_documented_roles = {name: set(cells) for name, cells in roles.items()} == {
                    name: set(cells) for name, cells in recorded_roles(summary_log).items()}
            exact = np.array_equal(target, meta["test"].target)
            length = (len(meta["test"]) + len(data["test_cells"]) - len(target)) / len(data["test_cells"])
            sequence_window = None
            if not exact and same_test_cells and length.is_integer() and length > 1:
                reconstructed = target_for_window(data, meta["test"], int(length))
                if np.array_equal(target, reconstructed.target):
                    sequence_window = int(length)
            error = pred - target
            rmse = float(np.sqrt(np.mean(error ** 2)) * 100)
            mae = float(np.mean(np.abs(error)) * 100)
            mape = float(np.mean(np.abs(error / target)) * 100)
            r2 = 1 - float(np.sum(error ** 2) / np.sum((target - target.mean()) ** 2))
            by_cell = (100 * np.sqrt(meta["test"].assign(se=error ** 2).groupby("cell").se.mean())
                       if exact else pd.Series(dtype=float))
            scores.append(dict(model=model, run=run_id, rows=len(target), mae=mae, rmse=rmse, mape=mape, r2=r2,
                               exact_paired_labels=exact, same_test_cells=same_test_cells, same_fit_cells=same_fit_cells,
                               sequence_window=sequence_window, cell_macro_rmse=by_cell.mean(),
                               worst_cell_rmse=by_cell.max()))
            audits.append(dict(model=model, run=run_id, rows=len(target), same_documented_roles=same_documented_roles,
                               exact_paired_labels=exact, same_test_cells=same_test_cells, same_fit_cells=same_fit_cells,
                               sequence_window=sequence_window))

    per_run = pd.DataFrame(scores)
    summary = per_run.groupby("model").agg(
        runs=("run", "size"), rows=("rows", "first"), rmse=("rmse", "mean"), rmse_std=("rmse", "std"),
        mae=("mae", "mean"), mape=("mape", "mean"), r2=("r2", "mean"),
        identical_runs=("exact_paired_labels", "sum"), same_test_cells_runs=("same_test_cells", "sum"),
        same_fit_cells_runs=("same_fit_cells", "sum"),
        recovered_sequence_window=("sequence_window", "first"),
        cell_macro_rmse=("cell_macro_rmse", "mean"), worst_cell_rmse=("worst_cell_rmse", "mean"),
    ).sort_values("rmse")
    summary["rows_max"] = per_run.groupby("model").rows.max()
    summary["rows"] = per_run.groupby("model").rows.min()
    per_run.to_csv(output / "article_runs.csv", index=False)
    summary.to_csv(output / "article_models.csv")
    save = output / "article_audit.json"
    save.write_text(json.dumps(audits, indent=2), encoding="utf-8")

    fig6 = pd.read_csv(author / "Figures/figure_6/SOC_Metrics_Summary_All_Datasets.csv")
    fig6.query("Dataset == 'NCM'").to_csv(output / "article_windows.csv", index=False)
    fig12 = pd.read_csv(author / "Figures/figure_12/summaries.csv")
    fig12.query("dataset == 'NCM' and panel == 'a'").to_csv(output / "article_loss_ablation.csv", index=False)
    print(summary.round(5).to_string())


if __name__ == "__main__":
    run()
