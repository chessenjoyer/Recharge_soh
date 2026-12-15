"""Compare shared and regime-specific blend weights, the ReCharge release and Peng on XJTU."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from experiments.xjtu_pooled.protocol import GROUPS
from soh.release.plot_style import paper_style

RESULTS = Path(__file__).parent / "results"
SERIES = {
    "shared": ("Единый ансамбль на шесть режимов", "*", "#184f85"),
    "test": ("Смешанный ансамбль, веса по режимам", "o", "#126c73"),
    "physics": ("Физические модели, веса по режимам", "P", "#519756"),
    "no_physics": ("Контрольные модели, веса по режимам", "s", "#86959d"),
    "release": ("Действующий ReCharge", "D", "#54528a"),
    "paper": ("Peng, таблица 10", "^", "#ba662d"),
}


def plot(comparison, output):
    rows = pd.read_csv(comparison).set_index("group", verify_integrity=True).loc[list(GROUPS)]
    y = np.arange(len(rows))
    with paper_style():
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 6.2))
        fig.subplots_adjust(left=.115, right=.965, bottom=.28, top=.79, wspace=.19)
        fig.text(.055, .94, "Оценка SoH на XJTU с общими и отдельными весами", fontsize=16, weight="bold")
        fig.text(.055, .876, "Базовые модели обучены на шести режимах. Звезда показывает один и тот же ансамбль во всех строках.", fontsize=10)
        for ax, metric, title in zip(axes, ("rmse_pp", "mape_pct"), ("RMSE, п.п. SoH", "MAPE, %"), strict=True):
            ax.set_title(title, fontsize=12, loc="left")
            sources = [k for k in SERIES if k != "paper" or metric == "rmse_pp"]
            values = rows[[f"{name}_{metric}" for name in sources]]
            if not np.isfinite(values).all().all() or (values < 0).any().any():
                raise ValueError(f"Missing or invalid {metric}")
            lo, hi = values.min(axis=1), values.max(axis=1)
            ax.hlines(y, lo, hi, color="#b4bfc2", lw=.85, zorder=1)
            for name, shift in zip(sources, np.linspace(-.29, .29, len(sources)), strict=True):
                _, marker, color = SERIES[name]
                score = rows[f"{name}_{metric}"]
                size = {"shared": 82, "test": 38}.get(name, 25)
                ax.scatter(score, y+shift, color=color, marker=marker, s=size,
                           edgecolors="white", linewidths=.45, zorder=4 if name in ("shared", "test") else 3)
            margin = .08 * max(float(hi.max() - lo.min()), .1)
            ax.set_xlim(max(0, lo.min() - margin), hi.max() + margin)
            ax.set_ylim(len(y)-.54, -.54)
            ax.set_yticks(y, [g.removeprefix("XJTU-") for g in GROUPS])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
            ax.grid(axis="x", color="#a6b0b5", alpha=.28, lw=.5)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#a6b0b5")
            ax.tick_params(which="both", left=False, right=False, top=False, direction="out")
            ax.minorticks_off()
        fig.text(.055, .185, "Меньше — лучше. Тест охватывает 13 батарей. В таблице 10 Peng приведена RMSE.", fontsize=10)
        handles = [Line2D([], [], linestyle="none", marker=marker, color=color, label=label)
                   for label, marker, color in SERIES.values()]
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.045, .031), ncol=2,
                   frameon=False, handletextpad=.3, columnspacing=2, fontsize=10)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=210, bbox_inches=None, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=RESULTS / "comparison.csv")
    parser.add_argument("--output", type=Path, default=RESULTS / "comparison.png")
    args = parser.parse_args()
    plot(args.comparison, args.output)
