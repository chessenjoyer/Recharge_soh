"""Render the matched online and retrospective SoH comparisons."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from soh.constants import DEFAULT_SEED, PGKAN_DATASETS, PROCESSED_RESULTS, PROJECT_ROOT, TABLE71_BLENDS_NAMES
from soh.release.plot_style import paper_style


def draw(table, methods, output):
    with paper_style():
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.1, 4.65))
        fig.subplots_adjust(left=.16, right=.98, top=.98, bottom=.23, wspace=.15)
        y = np.arange(len(table))
        offsets = np.linspace(-.22, .22, len(methods))
        for ax, metric, label in zip(axes, ("rmse", "mape"), ("RMSE, п.п. SoH", "MAPE, %"), strict=True):
            for (prefix, name, marker, color), off in zip(methods, offsets, strict=True):
                col = f"{prefix}_{metric}"
                if col in table:
                    ax.scatter(table[col], y + off, label=name, marker=marker, color=color, s=25, zorder=3)
            ax.set(yticks=y, yticklabels=table.index, xlabel=label)
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xlim(left=0)
            ax.grid(axis="x", which="major", linewidth=.55, color=".88")
            ax.tick_params(labelsize=9)
        axes[0].invert_yaxis()
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
        fig.savefig(output, dpi=175)
        plt.close(fig)


def draw_yohannes(table, output):
    """Compare like-for-like offline errors by chemistry on the archived test cycles."""
    table = table.set_index("dataset", verify_integrity=True)
    if len(table) != 8 or not table.exact_test_labels.all():
        raise ValueError("All eight original test sets are required")
    with paper_style():
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.5, 3.9))
        fig.subplots_adjust(left=.15, right=.98, top=.93, bottom=.24, wspace=.14)
        y = np.arange(len(table))
        for ax, metric in zip(axes, ("rmse", "mape"), strict=True):
            for ref, name, offset, marker, color in (
                ("metrics", "Среднее ошибок 10 авторских сетей", -.12, "o", "#00775c"),
                ("forecasts", "Ошибка среднего прогноза 10 сетей", .12, "^", "#ac5128"),
            ):
                ax.scatter(table[f"{metric}_gain_vs_mean10_{ref}_pct"], y+offset, marker=marker, s=25, color=color, label=name)
            ax.set_xlabel(f"Снижение {metric.upper()}, %")
            ax.set_yticks(y, table.index)
            ax.yaxis.set_minor_locator(NullLocator())
            ax.axvline(0, color="#222", lw=.8, zorder=0)
            ax.grid(axis="x", color=".88", lw=.5)
        axes[0].invert_yaxis()
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8)
        fig.savefig(output, dpi=175)
        plt.close(fig)


def draw_authors(wang, pgkan, output):
    wang = wang.set_index("group", verify_integrity=True).loc[list(TABLE71_BLENDS_NAMES)]
    pgkan = pgkan.set_index("group", verify_integrity=True).loc[list(PGKAN_DATASETS)]
    if not wang.experiments.eq(10).all() or not pgkan.seed.eq(DEFAULT_SEED).all():
        raise ValueError("Expected ten archived Wang runs per group and a fixed PGKAN seed 42")
    upper = np.arange(len(wang))
    lower = np.arange(len(pgkan)) + len(wang) + 2
    ticks = [*upper, *lower]
    labels = [g.replace("_", " ") for g in wang.index] + list(pgkan.index)
    with paper_style():
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.2, 7))
        fig.subplots_adjust(left=.14, right=.98, top=.98, bottom=.15, wspace=.15)
        for ax, metric, unit, title in zip(axes, ("rmse", "mape"), ("pp", "pct"),
                                            ("RMSE, п.п. SoH", "MAPE, %"), strict=True):
            name = metric + "_" + unit
            author_wang = ax.errorbar(wang["wang_" + name], upper-.12, xerr=wang[f"wang_{metric}_sd_{unit}"],
                                      fmt="o", ms=4, color="#404040", elinewidth=.9, capsize=2.5,
                                      label="Wang, среднее ± SD (10 запусков)")
            offline = ax.scatter(wang["recharge_" + name], upper+.12, marker="D", color="#3e5f99", s=23,
                                 label="ReCharge offline", zorder=3)
            author_pgkan = ax.scatter(pgkan["author_" + name], lower-.12, marker="s", color="#a34c24", s=25,
                                      label=f"PGKAN, seed {DEFAULT_SEED}", zorder=3)
            online = ax.scatter(pgkan["online_" + name], lower+.12, marker="^", color="#00775c", s=29,
                                label="ReCharge online", zorder=3)
            ax.set(yticks=ticks, yticklabels=labels, xlabel=title, xlim=(0, None))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.axhline(len(wang)-.35, color=".75", lw=.6)
            ax.grid(axis="x", which="major", linewidth=.55, color=".88")
            ax.tick_params(labelsize=9)
        for y, caption in [(-1.05, "Wang  ·  11 групп, 10 запусков на группу"),
                           (len(wang)+1, "PGKAN  ·  одна модель на каждый датасет")]:
            axes[0].text(.01, y, caption, transform=axes[0].get_yaxis_transform(),
                         va="center", ha="left", fontsize=9, fontweight="bold")
        axes[0].set_ylim(lower[-1]+.6, -1.7)
        handles = [author_wang, offline, author_pgkan, online]
        fig.legend(handles, [h.get_label() for h in handles], loc="lower center", ncol=2, frameon=False, fontsize=9)
        fig.savefig(output, dpi=175)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=PROCESSED_RESULTS)
    parser.add_argument("--figures", type=Path, default=PROJECT_ROOT / "Figures")
    parser.add_argument("--authors-only", action="store_true", help="Draw the completed Wang and PGKAN comparisons")
    parser.add_argument("--challenge-only", action="store_true", help="Show changes on the six Peng challenge groups")
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    if args.challenge_only:
        frame = pd.read_csv(args.results / "peng_online_challenge/similarity_comparison.csv")
        with paper_style():
            fig, ax = plt.subplots(figsize=(7.5, 3.5))
            fig.subplots_adjust(left=.17, bottom=.21, top=.89, right=.96)
            y = np.arange(len(frame))
            for metric, label, offset, marker, color in (("rmse_pp", "RMSE", -.12, "o", "#256b80"),
                                                        ("mape_pct", "MAPE", .12, "s", "#ab5b24")):
                ax.scatter(frame["gain_pct_macro_"+metric], y+offset, label=label, color=color, marker=marker, s=32)
            ax.axvline(0, color=".45", lw=.9)
            ax.grid(axis="x", lw=.5, color=".85")
            ax.set(yticks=y, yticklabels=frame.unit, xlabel="Снижение ошибки относительно прошлого эксперимента, %")
            ax.yaxis.set_minor_locator(NullLocator())
            ax.invert_yaxis()
            ax.legend(loc="lower right", frameon=False)
            fig.savefig(args.figures / "online_challenge.png", dpi=175)
            plt.close(fig)
        return
    if args.authors_only:
        folder = args.results / "author_refit"
        draw_authors(pd.read_csv(folder / "wang_archive.csv"), pd.read_csv(folder / "pgkan_online.csv"),
                     args.figures / "wang_pgkan_comparison.png")
        return
    source = pd.read_csv(args.results / "architecture_search/peng_tuned_comparison.csv").set_index("unit")
    bagged = pd.read_csv(args.results / "peng_tabm/summary.csv").query("model == 'new_cell_bagged'").set_index("unit")
    if set(source.index) != set(bagged.index) or source.index.has_duplicates or bagged.index.has_duplicates:
        raise ValueError("Mismatched or duplicated Peng groups")
    data = source.rename(columns={c: c.removesuffix("_pp").removesuffix("_pct") for c in source})
    data["stack_rmse"] = bagged.macro_rmse_pp
    data["stack_mape"] = bagged.macro_mape_pct
    draw(data, [("peng", "Peng, минимум таблицы 10", "D", "#191919"),
                ("single", "Одиночная по валидации", "x", "#777777"),
                ("causal", "Прежняя смесь с трендами", "o", "#00775c"),
                ("stack", "Смесь по батареям, TabM в подборе", "^", "#ac5128")],
         args.figures / "online_blend_refit.png")
    matched = pd.read_csv(args.results / "full_suite/matched_modes.csv").query("role == 'blend'")
    cols = ["macro_rmse_pp", "macro_mape_pct"]
    wide = matched.pivot(index="group", columns="mode", values=cols)
    wide.columns = [f"{mode}_{'rmse' if key == cols[0] else 'mape'}" for key, mode in wide.columns]
    wide = wide.reindex(matched.group.drop_duplicates())
    draw(wide, [("online", "Online", "o", "#00775c"),
                ("offline_scaling", "Полная запись для скейлера", "^", "#ac5128"),
                ("offline", "Полная запись для скейлера и возраста", "D", "#555196")],
         args.figures / "matched_modes_refit.png")
    draw_yohannes(pd.read_csv(args.results / "yohannes_chemistries/matched_offline.csv"),
                  args.figures / "yohannes_matched_gain.png")


if __name__ == "__main__":
    main()
