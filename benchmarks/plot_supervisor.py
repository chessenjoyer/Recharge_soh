"""Plot the strict-online comparison shown in the supervisor's Word report."""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from soh.constants import PROJECT_ROOT
from soh.release.plot_style import paper_style


def plot_gain(scores, output):
    """Show one prespecified ensemble's RMSE against Peng's published per-group minimum."""
    gains = scores["causal_gain_vs_peng_pct"]
    with paper_style(), plt.rc_context({"savefig.bbox": None}):
        fig, ax = plt.subplots(figsize=(7, 3.72))
        fig.subplots_adjust(left=0.19, right=0.97, bottom=0.16, top=0.89)
        colours = ["#14796f" if value >= 0 else "#9d512b" for value in gains]
        ax.barh(scores["unit"], gains, height=0.48, color=colours, zorder=2)
        ax.invert_yaxis()
        step = 20
        low = min(0, math.floor(gains.min() / step) * step)
        high = max(0, math.ceil(gains.max() / step) * step)
        ax.set_xticks(range(low, high + 1, step))
        ax.set_xlim(low - 10, high + 5)
        ax.tick_params(axis="both", which="major", labelsize=8.6)
        ax.tick_params(axis="y", which="both", length=0, pad=5)
        ax.tick_params(axis="x", which="both", top=False)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.grid(axis="x", which="major", linewidth=0.45, color="#d4dcdf")
        ax.set_axisbelow(True)
        ax.axvline(0, color="#263640", linewidth=0.9, zorder=1)
        ax.set_xlabel("Снижение RMSE, %", fontsize=9)
        ax.set_title("Изменение ошибки относительно минимума Peng",
                     loc="left", fontsize=10, pad=6)
        for y, value in enumerate(gains):
            label = f"{value:+.1f}".replace(".", ",").replace("-", "−")
            positive = value >= 0
            ax.annotate(label, (value, y), xytext=(3 if positive else -3, 0),
                        textcoords="offset points", va="center",
                        ha="left" if positive else "right", fontsize=8)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=250, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=PROJECT_ROOT / "processed_results"
                        / "peng_online_selection" / "comparison.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scores = pd.read_csv(args.scores)
    if "test_selected_rmse_pp" in scores:
        scores = pd.DataFrame({"unit": scores.group,
                               "causal_gain_vs_peng_pct": 100 * (1 - scores.test_selected_rmse_pp / scores.paper_rmse_pp)})
    plot_gain(scores, args.output)


if __name__ == "__main__":
    main()
