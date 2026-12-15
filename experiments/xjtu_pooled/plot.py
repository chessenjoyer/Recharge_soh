"""Compare separate and pooled predictions on the same held-out XJTU batteries."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from experiments.xjtu_pooled.protocol import GROUPS, MODES
from soh.release.plot_style import paper_style


RESULTS = Path(__file__).parent / "results"
STYLES = {
    "separate": ("Отдельное обучение", "o", "#43566b"),
    "pooled_blind": ("Общее, без метки режима", "s", "#148877"),
    "pooled_tagged": ("Общее, с меткой режима", "D", "#bb5732"),
}
MODELS = {"catboost": "CatBoost", "blend": "Ансамбль"}
METRICS = {"test_rmse_pp": "RMSE, п.п. SoH", "test_mape_pct": "MAPE, %"}


def plot(comparison, output):
    results = pd.read_csv(comparison)
    sample = results[results.group.isin(GROUPS) & results.model.isin(MODELS)]
    data = sample.set_index(["model", "mode", "group"], verify_integrity=True)
    keys = pd.MultiIndex.from_product([MODELS, MODES, GROUPS], names=data.index.names)
    values = data.loc[keys, list(METRICS)].sort_index()
    if not np.isfinite(values).all().all() or (values < 0).any().any():
        raise ValueError("Missing or negative test errors")

    y = np.arange(len(GROUPS))
    with paper_style():
        fig, axes = plt.subplots(2, 2, sharex="col", sharey=True, figsize=(10, 7.3))
        fig.subplots_adjust(left=.14, right=.97, top=.84, bottom=.16, hspace=.40, wspace=.23)
        fig.text(.055, .953, "Совместное обучение на режимах XJTU", fontsize=17, weight="bold")
        fig.text(.055, .903, "Ошибки на отложенных батареях. Чем левее точка, тем точнее прогноз.", fontsize=11)
        for i, (model, label) in enumerate(MODELS.items()):
            for j, (metric, unit) in enumerate(METRICS.items()):
                ax = axes[i, j]
                ax.set_title(f"{label}   ·   {unit}", loc="left", fontsize=12, pad=9)
                for mode, offset in zip(MODES, (-.19, 0, .19), strict=True):
                    _, marker, color = STYLES[mode]
                    score = values.loc[(model, mode), metric].reindex(GROUPS)
                    ax.scatter(score, y + offset, marker=marker, c=color, s=22, zorder=3,
                               edgecolors="white", linewidths=.35)
                ax.set_xlim(0, 1.06 * values[metric].max())
                ax.set_ylim(len(y) - .55, -.55)
                ax.set_yticks(y, [g.removeprefix("XJTU-") for g in GROUPS])
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
                ax.set_axisbelow(True)
                ax.grid(axis="x", color="#a6b0b5", alpha=.32, lw=.5)
                ax.grid(axis="y", color="#b6bec2", alpha=.27, lw=.5)
                ax.spines[["top", "right", "left"]].set_visible(False)
                ax.spines["bottom"].set_color("#a6b0b5")
                ax.minorticks_off()
                ax.tick_params(which="both", top=False, left=False, right=False, direction="out", labelbottom=True)
        handles = [Line2D([], [], linestyle="none", marker=marker, color=color, label=label)
                   for label, marker, color in STYLES.values()]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.51, .038),
                   ncol=3, frameon=False, handletextpad=.3, columnspacing=1.5, fontsize=10)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=210, bbox_inches=None, facecolor="white")
        plt.close(fig)


def plot_reference(comparison, output):
    """Plot pooled TabPFN minus each reference on the same held-out batteries."""
    data = pd.read_csv(comparison).set_index("group", verify_integrity=True).loc[list(GROUPS)]
    series = {"recharge": ("ReCharge", "o", "#176d75"),
              "paper": ("Peng, таблица 10", "D", "#a35428")}
    panels = (("rmse_pp", "Изменение RMSE, п.п. SoH", ("recharge", "paper")),
              ("mape_pct", "Изменение MAPE, п.п.", ("recharge",)))
    y = np.arange(len(data))
    with paper_style():
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.5, 5.4))
        fig.subplots_adjust(left=.12, right=.985, bottom=.25, top=.76, wspace=.22)
        fig.text(.05, .946, "TabPFN с меткой режима на отложенных батареях XJTU",
                 fontsize=16, weight="bold")
        fig.text(.05, .875, "TabPFN обучена на шести режимах. Сравнение на тех же 13 ячейках, пять запусков.",
                 fontsize=10)
        for ax, (metric, title, references) in zip(axes, panels, strict=True):
            ax.set_title(title, fontsize=11, loc="left")
            delta = pd.DataFrame({r: data[f"test_{metric}"] - data[f"{r}_{metric}"] for r in references})
            if not np.isfinite(delta).all().all():
                raise ValueError(f"Non-finite reference error for {metric}")
            bound = 1.36 * max(delta.abs().max().max(), .01)
            ax.set_xlim(-bound, bound)
            ax.axvline(0., color="#515e66", lw=1.1, zorder=1)
            for r, off in zip(references, (-.17, .17) if len(references) == 2 else (0.,), strict=True):
                _, marker, color = series[r]
                ax.hlines(y + off, 0., delta[r], color=color, alpha=.68, lw=1.2)
                ax.scatter(delta[r], y + off, marker=marker, c=color, s=22, zorder=3)
                for pos, value in enumerate(delta[r]):
                    offset = 5 if value >= 0 else -5
                    signed = f"{value:+.3f}".replace(".", ",").replace("-", "−")
                    ax.annotate(signed, (value, pos + off), xytext=(offset, 0),
                                textcoords="offset points", ha="left" if offset > 0 else "right",
                                va="center", color=color, fontsize=8)
            ax.set_yticks(y, [g.removeprefix("XJTU-") for g in GROUPS])
            ax.set_ylim(len(y) - .55, -.55)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace("-", "−").replace(".", ",")))
            ax.grid(axis="x", color="#a6b0b5", alpha=.28, lw=.5)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#a6b0b5")
            ax.tick_params(which="both", left=False, right=False, top=False, direction="out")
            ax.minorticks_off()
        fig.text(.05, .137, "Слева от нуля ошибка общей TabPFN ниже, справа — выше.", fontsize=10)
        handles = [Line2D([], [], linestyle="none", marker=marker, color=color, label=label)
                   for label, marker, color in series.values()]
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.04, .023), ncol=2,
                   frameon=False, handletextpad=.3, columnspacing=1.8, fontsize=10)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=210, bbox_inches=None, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabpfn", action="store_true", help="Compare pooled TabPFN with ReCharge and Peng.")
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stem, render = ("tabpfn_reference", plot_reference) if args.tabpfn else ("comparison", plot)
    render(args.comparison or RESULTS / f"{stem}.csv", args.output or RESULTS / f"{stem}.png")
