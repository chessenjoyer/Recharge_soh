"""Plot Wang loss ablations on the 42 out-of-fold development batteries."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from soh.release.plot_style import paper_style


def main():
    results = Path(__file__).parent / "results"
    cells = pd.read_csv(results / "by_cell.csv").query("stage == 'oof'")
    order = ["data", "dynamics", "direction", "both"]
    labels = ["Только\nSoH", "Динамика", "Направление", "Оба\nштрафа"]
    palette = ["#4073a8", "#cf742c", "#20806d"]
    with paper_style():
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), constrained_layout=True)
        for ax, (endpoint, title) in zip(axes, [("wang", "Wang PINN4SOH"),
                                              ("blend", "Ансамбль с долей Wang 14%")], strict=True):
            scores = cells[cells.endpoint == endpoint].pivot(index=["fold", "cell"], columns="variant", values="rmse_pp")[order]
            counts = scores.groupby(level="fold").size()
            if counts.to_dict() != {0: 14, 1: 14, 2: 14} or scores.isna().any().any():
                raise ValueError(f"{endpoint}: expected all four ablations on 14 batteries in each fold")
            for fold, row in scores.groupby(level="fold").mean().iterrows():
                ax.plot(range(4), row, color=palette[fold], marker="o", markersize=4, label=f"Фолд {fold + 1}")
            average = scores.mean()
            reference = pd.read_csv(results / "summary.csv").query("stage == 'oof' and endpoint == @endpoint")
            np.testing.assert_allclose(average, reference.set_index("variant").loc[order, "rmse_pp"])
            ax.plot(range(4), average, color="#242424", linestyle="--", linewidth=1.8, label="Все 42 батареи")
            ax.set(xticks=range(4), xticklabels=labels, title=title, ylabel="RMSE, п.п. SoH")
            ax.tick_params(axis="x", which="both", top=False)
            ax.grid(axis="y", alpha=.2)
            ax.margins(x=.08, y=.15)
        axes[0].legend(fontsize=8, loc="upper right", frameon=True, framealpha=.95)
        fig.savefig(results / "wang_loss_by_fold.png", dpi=210)
        plt.close(fig)


if __name__ == "__main__":
    main()
