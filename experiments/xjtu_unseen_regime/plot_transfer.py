"""Plot the matched-size CatBoost transfer control for the same query cells and seed."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.xjtu_pooled.protocol import GROUPS
from soh.release.plot_style import paper_style


def main():
    results = Path(__file__).parent / "results"
    data = pd.read_csv(results / "matched_control_mode.csv").set_index("group", verify_integrity=True)
    modes = data.loc[list(GROUPS)]
    if modes.cells.sum() != 42 or modes.rows.sum() != 17559:
        raise ValueError("Expected the complete XJTU development split")
    numbers = modes[["seen_rmse_pp", "unseen_rmse_pp", "seen_mape_pct", "unseen_mape_pct"]]
    np.testing.assert_allclose(numbers.mean(), data.loc["macro", numbers.columns].to_numpy(dtype=float))
    y = np.arange(len(modes))
    with paper_style():
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.8, 3.8))
        for ax, metric, title in zip(axes, ["rmse_pp", "mape_pct"], ["RMSE, п.п. SoH", "MAPE, %"], strict=True):
            seen, unseen = modes[f"seen_{metric}"], modes[f"unseen_{metric}"]
            ax.hlines(y, np.minimum(seen, unseen), np.maximum(seen, unseen), linewidth=1.5, color="#949fa9")
            ax.scatter(seen, y, color="#167769", marker="o", s=45, zorder=3, label="Режим представлен в обучении")
            ax.scatter(unseen, y, color="#b85226", marker="D", s=34, zorder=3, label="Режим целиком исключён")
            ax.set_xlabel(title)
            ax.set_xlim(left=0)
            ax.grid(axis="x", alpha=.2)
            ax.set_yticks(y, [g.removeprefix("XJTU-") for g in modes.index])
        axes[0].invert_yaxis()
        axes[0].set_ylabel("Режим оцениваемых батарей")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9)
        fig.subplots_adjust(left=.15, right=.985, bottom=.22, top=.97, wspace=.12)
        fig.savefig(results / "catboost_regime_transfer.png", dpi=210)
        plt.close(fig)


if __name__ == "__main__":
    main()
