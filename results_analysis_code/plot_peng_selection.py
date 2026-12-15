"""Plot paired test-error changes for each Peng group from the frozen selection."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from soh.constants import PROCESSED_RESULTS, PROJECT_ROOT
from soh.release.plot_style import paper_style


def signed_number(value):
    if abs(value) < 1e-12:
        return "0"
    return f"{value:+.4f}".replace("-", "−").replace(".", ",")


def plot(comparison, output):
    data = pd.read_csv(comparison).set_index("group", verify_integrity=True)
    if len(data) != 11:
        raise ValueError("Expected the eleven Peng groups")
    metrics = (("rmse_pp", "RMSE, п.п. SoH"), ("mape_pct", "MAPE, п.п."))
    needed = ["paper_rmse_pp", *[f"test_{m}_{k}" for k, _ in metrics for m in ("current", "selected")]]
    if not np.isfinite(data[needed]).all().all():
        raise ValueError("Missing or non-finite error in comparison")
    lagging = data.test_current_rmse_pp > data.paper_rmse_pp
    labels = data.index.tolist()
    y = np.arange(len(labels))

    with paper_style():
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.2, 5.45))
        fig.subplots_adjust(left=.18, right=.9, bottom=.185, top=.80, wspace=.49)
        fig.text(.055, .95, "Изменение тестовой ошибки ReCharge на группах Peng",
                 fontsize=16, fontweight="bold", ha="left")
        fig.text(.055, .895, "Новый ансамбль минус исходный. Отрицательное значение означает снижение ошибки.",
                 fontsize=10, ha="left")
        for ax, (metric, title) in zip(axes, metrics, strict=True):
            delta = data[f"test_selected_{metric}"] - data[f"test_current_{metric}"]
            values = delta.to_numpy()
            spread = max(abs(values.min()), abs(values.max()), .001)
            ax.set_xlim(min(0, values.min()) - .06 * spread, max(0, values.max()) + .08 * spread)
            ax.set_title(title, fontsize=11, loc="left")
            ax.axvline(0, color="#687883", lw=.85)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−").replace(".", ",")))
            ax.grid(axis="x", color="#a6b0b5", alpha=.28, lw=.5)
            ax.tick_params(axis="both", which="both", left=False, right=False, top=False, direction="out")
            ax.minorticks_off()
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#a6b0b5")
            for i, (name, value) in enumerate(delta.items()):
                tone = "#277763" if value < -1e-12 else "#ad5431" if value > 1e-12 else "#65727c"
                ax.hlines(i, min(value, 0), max(value, 0), lw=2, color=tone)
                ax.plot(value, i, marker="D" if lagging.loc[name] else "o", ms=5.1,
                        color=tone, linestyle="none", zorder=3)
                ax.text(1.02, i, signed_number(value), transform=ax.get_yaxis_transform(),
                        color=tone, fontsize=9, va="center", ha="left")
        axes[0].set_yticks(y, labels)
        axes[0].set_ylim(len(labels)-.6, -.55)
        legend = [Line2D([], [], marker=mark, linestyle="none", markersize=5, color="#374957", label=label)
                  for mark, label in (("D", "Исходная RMSE выше минимума Peng"), ("o", "Остальные группы"))]
        fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(.05, .035), ncol=2,
                   frameon=False, handletextpad=.1, columnspacing=1.6, fontsize=9.5)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=220, facecolor="white", bbox_inches=None)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=PROCESSED_RESULTS / "peng_online_selection/comparison.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "Figures/peng_online_selection.png")
    args = parser.parse_args()
    plot(args.comparison, args.output)
