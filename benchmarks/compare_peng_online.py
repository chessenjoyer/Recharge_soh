"""Match three online runs cycle by cycle and compare them to Peng Table 10."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from soh.constants import XJTU_PENG2026_BENCHMARK_SEEDS
from soh.release.plot_style import paper_style

INDEX = ["seed", "cell", "original_row"]
MODELS = ("original", "causal", "tabpfn")


def matched_predictions(unit, original, causal, tabpfn):
    prior = pd.read_csv(original / unit / "test_predictions.csv").set_index(INDEX, verify_integrity=True).sort_index()
    new = pd.read_csv(causal / unit / "test_predictions.csv.gz")
    cols = [f"seed_{s}" for s in XJTU_PENG2026_BENCHMARK_SEEDS]
    new = new.melt(id_vars=["cell", "original_row", "target"], value_vars=cols,
                   var_name="seed", value_name="causal")
    new["seed"] = new.seed.str.removeprefix("seed_").astype(int)
    new = new.set_index(INDEX, verify_integrity=True).sort_index()
    multi = pd.read_csv(tabpfn / f"{unit}_predictions.csv.gz").set_index(INDEX, verify_integrity=True).sort_index()
    out = prior[["target", "blend"]].rename(columns={"blend": "original"}).copy()
    for frame, field, method in ((new, "causal", "causal"), (multi, "equal_blend", "tabpfn")):
        if not frame.index.equals(out.index):
            raise ValueError(f"{unit}/{method}: battery, cycle or seed mismatch")
        np.testing.assert_allclose(frame.target, out.target, atol=1e-12, rtol=0)
        out[method] = frame[field]
    if not np.isfinite(out.to_numpy()).all() or (out.target <= 0).any():
        raise ValueError(f"Invalid estimate or capacity in {unit}")
    return out


def compare(original, causal, tabpfn):
    previous = pd.read_csv(original / "summary.csv").query("role == 'blend'").set_index("unit")
    updated = pd.read_csv(causal / "summary.csv").set_index("unit")
    multiview = pd.read_csv(tabpfn / "summary.csv").query("model == 'equal_blend'").set_index("unit")
    if not set(previous.index) == set(updated.index) == set(multiview.index):
        raise ValueError("The three runs must cover the same units")
    rows, cells = [], []
    for unit, reference in previous.iterrows():
        matched = matched_predictions(unit, original, causal, tabpfn)
        if set(matched.index.get_level_values("seed")) != set(XJTU_PENG2026_BENCHMARK_SEEDS):
            raise ValueError(f"Seed coverage differs for {unit}")
        per_seed, row = {}, dict(unit=unit, test_cells=int(reference.test_cells),
                                  cycles=int(reference.scored_rows), peng_model=reference.peng_best_model,
                                  peng_rmse_pp=reference.peng_best_rmse_pp)
        for name, table in zip(MODELS, (previous, updated, multiview), strict=True):
            err = matched[name] - matched.target
            cell = pd.DataFrame(dict(mse=err.pow(2), mape=err.abs() / matched.target)).groupby(["seed", "cell"]).mean()
            cell["rmse_pp"] = 100 * np.sqrt(cell.pop("mse"))
            cell["mape_pct"] = 100 * cell.pop("mape")
            means = cell.groupby("seed").mean()
            per_seed[name] = means
            med = means.median()
            np.testing.assert_allclose([med.rmse_pp, med.mape_pct],
                                       table.loc[unit, ["macro_rmse_pp", "macro_mape_pct"]].astype(float), atol=1e-9, rtol=0)
            if not (matched.groupby("seed").size() == row["cycles"]).all() or len(cell) != len(means) * row["test_cells"]:
                raise ValueError(f"Score counts differ for {unit}")
            row.update({f"{name}_{k}": v for k, v in med.items()})
            row[f"{name}_gain_vs_peng_pct"] = 100 * (1 - med.rmse_pp / row["peng_rmse_pp"])
            cells.append(cell.reset_index().assign(unit=unit, model=name))
        for name in MODELS[1:]:
            row[f"{name}_seeds_better_both_vs_original"] = int((per_seed[name] < per_seed["original"]).all(axis=1).sum())
        rows.append(row)
    return pd.DataFrame(rows), pd.concat(cells, ignore_index=True)


def plot_scores(table, path):
    import matplotlib.pyplot as plt

    from matplotlib.ticker import NullLocator

    with paper_style():
        fig, ax = plt.subplots(figsize=(7.4, 4.35), layout="constrained")
        y = np.arange(len(table))
        for col, label, offset, marker, color in (
            ("peng_rmse_pp", "Peng, минимум таблицы 10", -.21, "D", "#222222"),
            ("original_rmse_pp", "Исходный ансамбль", -.07, "x", "#777777"),
            ("causal_rmse_pp", "Ансамбль с трендами", .07, "o", "#00775c"),
            ("tabpfn_rmse_pp", "TabPFN, три входа", .21, "^", "#aa5522"),
        ):
            ax.scatter(table[col], y + offset, label=label, marker=marker, color=color, s=30, zorder=3)
        ax.set_yticks(y, table.unit)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.invert_yaxis()
        ax.set_xlim(left=0)
        ax.grid(axis="x", which="major", color=".88", linewidth=.45)
        ax.set_xlabel("RMSE, п.п. SoH")
        ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.125), frameon=False)
        fig.savefig(path)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "causal", "tabpfn", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    summary, cells = compare(args.original, args.causal, args.tabpfn)
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "peng_online_comparison.csv", index=False)
    cells.to_csv(args.output / "peng_online_cells.csv", index=False)
    if args.figure:
        plot_scores(summary, args.figure)


if __name__ == "__main__":
    main()
