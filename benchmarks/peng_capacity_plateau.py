"""Double matched parameter budgets until source-cell validation plateaus, then refit."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from soh.sequence_models import FAMILIES, closest_width, fit_window_model, parameter_count, search_widths
from soh.metrics import summarize
from soh.peng.run_data import window_fold
from soh.peng.data import article_archive, author_api, cell_rows, read_cells, source_folds, split_paths, targets
from soh.soh_models import pinned_kan


# Older notebooks import these names from the original experiment.
run = fit_window_model
fold_data = window_fold


def plot_curves(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from soh.release.plot_style import paper_style

    scores = pd.read_csv(directory / "curve.csv")
    names = {"lstm": "LSTM", "gru": "GRU", "transformer": "Transformer", "kan": "KAN", "kan_pi": "PI-KAN"}
    with paper_style():
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5))
        for ax, (metric, unit) in zip(axes, [("macro_rmse_pp", "RMSE, п.п. SoH"), ("macro_mape_pct", "MAPE, %")], strict=True):
            for family, rows in scores.groupby("family", sort=False):
                ax.plot(rows.budget / 1000, rows[metric], marker="o", ms=4, label=names[family])
            budgets = sorted(scores.budget.unique() / 1000)
            ax.set_xscale("log", base=2)
            ax.set_xticks(budgets, [str(int(b)) for b in budgets])
            ax.set_xlabel("Бюджет параметров, тыс.")
            ax.set_ylabel(unit)
            ax.grid(axis="y", alpha=.3)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
        fig.subplots_adjust(bottom=.28, wspace=.28)
        fig.savefig(directory / "validation_curve.png")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("sources", "reference", "output"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    directory = args.sources / "peng_srl_soh"
    author = author_api(directory.resolve())
    record = article_archive(directory)[0]["XJTU-2C"]
    paths, test_paths = split_paths(args.sources/"wang_pinn4soh_full/data", "XJTU", 0, record, author)
    cells = read_cells(paths, record, author)
    ids, _ = cell_rows(cells)
    y = targets(cells, 2.)
    lock = json.loads((args.reference/"selection.json").read_bytes())
    kan = pinned_kan(args.sources/"pikan")
    folds = []
    for (source, valid), expected in zip(source_folds(cells), lock["folds"], strict=True):
        for group, name in ((source, "source"), (valid, "valid")):
            if [c.cell_id for c in group] != expected[name]:
                raise ValueError("Different validation fold")
        mask = np.isin(ids, expected["valid"])
        np.testing.assert_array_equal(ids[mask], cell_rows(valid)[0])
        folds.append((mask, window_fold(source, valid, author, 0, expected)))
    plan = search_widths(folds, ids, y, kan, output_dir=args.output, device=args.device)
    freeze = args.output/"selection.json"
    if freeze.exists() and json.loads(freeze.read_bytes()) != plan:
        raise ValueError("Selection changed; rerun in a fresh directory")
    freeze.write_text(json.dumps(plan, indent=2)+"\n", encoding="utf8")
    test = read_cells(test_paths, record, author)
    test_ids, rows = cell_rows(test)
    truth = targets(test, 2.)
    contexts = json.loads((args.reference/"contexts.json").read_bytes())
    results, details = [], []
    for seed in range(5):
        fold = window_fold(cells, test, author, seed, contexts[str(seed)])
        forecasts = {f: fit_window_model(f, plan["widths"][f], fold, kan, args.device, seed) for f in FAMILIES}
        forecasts["equal_blend"] = np.mean(list(forecasts.values()), axis=0)
        forecasts["weighted_blend"] = sum(plan["weights"][f]*forecasts[f] for f in FAMILIES)
        predictions = pd.DataFrame(dict(cell=test_ids, original_row=rows, target=truth, **forecasts))
        predictions.to_csv(args.output/f"test_predictions_{seed}.csv.gz", index=False)
        for model, pred in forecasts.items():
            metrics, detail = summarize(test_ids, truth, pred)
            results.append(dict(model=model, seed=seed, **metrics))
            details.append(detail.assign(model=model, seed=seed))
        print(f"Scored five families, test context {seed}", flush=True)
    scores = pd.DataFrame(results)
    scores.to_csv(args.output/"test_by_seed.csv", index=False)
    pd.concat(details).to_csv(args.output/"test_by_battery.csv", index=False)
    summary = scores.groupby("model")[["macro_rmse_pp", "macro_mape_pct"]].median().sort_values("macro_rmse_pp")
    summary.to_csv(args.output/"test.csv")
    plot_curves(args.output)
    print(summary)


if __name__ == "__main__":
    main()
