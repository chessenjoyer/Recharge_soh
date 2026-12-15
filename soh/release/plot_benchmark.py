"""Build benchmark tables and figures from saved results."""

import argparse
from io import StringIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

from soh.release.plot_style import paper_style
from soh.release.summary import (
    ncm_regime_lines,
    ncm_regime_results,
    read_best_observed,
    table71_lines,
)
from soh.constants import (
    PLOT_BENCHMARK_FIGURES as FIGURES,
    PLOT_BENCHMARK_GRID as GRID,
    PLOT_BENCHMARK_INK as INK,
    PLOT_BENCHMARK_MUTED as MUTED,
    PLOT_BENCHMARK_ORANGE as ORANGE,
    PLOT_BENCHMARK_PAPER_SOURCE as PAPER_SOURCE,
    PLOT_BENCHMARK_PURPLE as PURPLE,
    PLOT_BENCHMARK_TEAL as TEAL,
    PLOT_BENCHMARK_TRACE_COHORTS as TRACE_COHORTS,
    PROCESSED_RESULTS as RESULTS,
    PROJECT_ROOT as ROOT,
)


def load_comparison():
    scores = pd.read_csv(RESULTS / "comparison.csv")
    article = pd.read_csv(RESULTS / "published_table71.csv")
    group_keys = ["dataset", "group"]
    authors = (
        article.loc[article.model.eq("PIKAN (ours)")]
        .pivot(index=group_keys, columns="metric", values="converted_value")
        .rename(columns={"MAPE": "paper_opt_mape", "RMSE": "paper_opt_rmse"})
    )
    minima = (
        article.groupby([*group_keys, "metric"]).converted_value.min().unstack("metric")
        .rename(columns={"MAPE": "paper_min_mape", "RMSE": "paper_min_rmse"})
    )
    selected = scores.loc[scores.recipe.eq("guarded")].copy()
    prior = scores.loc[scores.recipe.eq("incumbent"), ["label", "full_rmse", "full_mape"]]
    table = selected.join(authors.join(minima), on=group_keys, validate="one_to_one").merge(
        prior.rename(columns={"full_rmse": "previous_full_rmse", "full_mape": "previous_full_mape"}),
        on="label", validate="one_to_one",
    )
    assert len(table) == 11 and table.label.is_unique
    for metric in ("rmse", "mape"):
        np.testing.assert_allclose(table[f"paper_min_{metric}"], table[f"table_{metric}"], rtol=0, atol=1e-12)
        table[f"change_{metric}_pct"] = 100 * (table[f"full_{metric}"] / table[f"previous_full_{metric}"] - 1)
    wins = (table.author_rmse < table.paper_min_rmse) & (table.author_mape < table.paper_min_mape)
    assert wins.equals(table.both_below_table)
    return table


def export_test_traces(artifacts, table):
    source = artifacts / "article_sources" / "upstream_pikan" / "Data"
    benchmark = artifacts / "pikan_table71" / "validation_upgrade"
    examples = []
    for label in TRACE_COHORTS:
        folder = benchmark / label
        metadata = pd.read_csv(folder / "test_rows_without_labels.csv")
        lock = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
        with np.load(folder / "base_predictions_without_labels.npz", allow_pickle=False) as cache:
            matrix = cache["base"]
            columns = cache["candidate_names"].tolist()
        assert len(matrix) == len(metadata)
        group = table.loc[table.label.eq(label)].iloc[0]
        recipes = {row["recipe"]: row["weights_pct"] for row in lock["subsets"]}
        for recipe, output in (("incumbent", "previous"), ("guarded", "current")):
            weights = recipes[recipe]
            assert sum(weights.values()) == 100 and set(weights).issubset(columns)
            metadata[output] = matrix @ np.array([weights.get(name, 0) / 100 for name in columns])
        metadata["measured"] = np.nan
        for cell, rows in metadata.groupby("cell", sort=False):
            raw = pd.read_csv(source / cell, usecols=["capacity"])
            metadata.loc[rows.index, "measured"] = (raw.capacity.to_numpy()[rows.cycle] / 2).astype(np.float32)
        metadata = metadata.loc[metadata.observable & metadata.measured.gt(0) & np.isfinite(metadata.measured)]
        for output, prefix in (("previous", "previous_full"), ("current", "full")):
            errors = metadata[output] - metadata.measured
            rmse = 100 * np.sqrt(errors.pow(2).groupby(metadata.cell).mean()).mean()
            mape = 100 * (errors.abs() / metadata.measured).groupby(metadata.cell).mean().mean()
            np.testing.assert_allclose([rmse, mape], [group[f"{prefix}_rmse"], group[f"{prefix}_mape"]],
                                       rtol=0, atol=1e-9)
        cell = sorted(metadata.cell.unique())[0]
        example = metadata.loc[metadata.cell.eq(cell), ["cycle", "measured", "previous", "current"]].copy()
        for key in ("measured", "previous", "current"):
            example[key] *= 100
        examples.append(example.assign(label=label, cell=Path(cell).stem))
    pd.concat(examples, ignore_index=True).to_csv(RESULTS / "test_traces.csv.gz", index=False, float_format="%.8f", compression={"method": "gzip", "mtime": 0})


def display(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def title(fig, heading, detail, footer, detail_y=.916):
    fig.text(.06, .965, heading, color=INK, fontsize=21, fontweight="bold", va="top")
    fig.text(.06, detail_y, detail, color=MUTED, fontsize=11, va="top")
    fig.text(.06, .03, footer, color=MUTED, fontsize=9.3, va="bottom")


def metric_axis(ax, xlabel):
    ax.set_xlabel(xlabel, labelpad=12)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.minorticks_off()
    ax.tick_params(axis="both", length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)


def cohort_axis(ax, table):
    ax.set_yticks(np.arange(len(table)), table.label.str.replace("_", " "))
    ax.set_ylim(len(table) - .48, -.52)
    for index in (5.5, 8.5, 9.5):
        ax.axhline(index, color=GRID, lw=1, zorder=0)


def load_readme_comparison():
    table = pd.DataFrame(read_best_observed())
    if table.empty or not table.label.is_unique:
        raise ValueError("The current comparison must contain one result per group")
    table["dataset"] = table.label.str.split("_").str[0]
    table["group_name"] = table.label.str.replace("_", " ")
    return table


def write_readme_comparison():
    readme = ROOT / "BENCHMARKS.md"
    content = readme.read_text(encoding="utf-8")
    for name, rows in (("benchmark-table", table71_lines()), ("ncm-regime-table", ncm_regime_lines())):
        start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
        before, remainder = content.split(start)
        _, after = remainder.split(end)
        content = "\n\n".join((f"{before}{start}", "\n".join(rows), f"{end}{after}"))
    readme.write_text(content, encoding="utf-8", newline="\n")


def readme_liu_figure(table):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 7.3), sharey=True)
    fig.subplots_adjust(left=.117, right=.96, top=.80, bottom=.137, wspace=.18)
    positions = np.arange(len(table))
    for ax, (metric, unit) in zip(axes, (("rmse", "RMSE, п.п. SoH"), ("mape", "MAPE, %")), strict=True):
        cohort_axis(ax, table)
        maximum = table[[f"paper_{metric}", metric]].max().max()
        for column, name, color, shift, digits, hatch in (
            (f"paper_{metric}", "Минимум Liu", "#dce4ec", -.18, 2, "///"),
            (metric, "ReCharge", TEAL, .18, 3, None),
        ):
            values = table[column]
            bars = ax.barh(positions + shift, values, height=.27, color=color, edgecolor="#405261",
                           lw=.5, hatch=hatch, label=name, zorder=2)
            ax.bar_label(bars, labels=[display(v, digits) for v in values], padding=4, fontsize=9)
        ax.set_xlim(0, maximum * 1.18)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        metric_axis(ax, unit)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.046, .869),
               frameon=False, ncols=2, fontsize=10.5)
    title(
        fig, "Оценка SoH на тесте Liu",
        "Ретроспективная оценка на 82 тестовых батареях в 11 группах.",
        "Расчёт offline использует полную запись батареи. Для каждой метрики взят отдельный минимум таблицы 7.1.",
    )
    return fig


def readme_ncm_regime_figure():
    scores = ncm_regime_results()
    regimes = ("2C", "3C", "R2.5", "NCM")
    positions = np.arange(len(regimes))
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), sharey=True)
    fig.subplots_adjust(left=.11, right=.96, top=.735, bottom=.19, wspace=.23)
    models = (
        ("PI-EKAN", "IAW-PI-EKAN", "#dce4ec", -.24, "///"),
        ("ReCharge compact", "ReCharge, общая модель", "#72a4ce", 0., ".."),
        ("ReCharge 3C specialist", "ReCharge с 3C-адаптацией", TEAL, .24, None),
    )
    for ax, (metric, unit) in zip(axes, (("rmse", "RMSE, п.п. SoH"), ("mape", "MAPE, %")), strict=True):
        maximum = 0
        for key, name, color, offset, hatch in models:
            values = [float(scores[key, regime][metric]) for regime in regimes]
            maximum = max(maximum, *values)
            bars = ax.barh(positions + offset, values, height=.21, color=color, edgecolor="#405261",
                           lw=.5, hatch=hatch, label=name, zorder=2)
            ax.bar_label(bars, labels=[display(value, 3) for value in values], padding=4, fontsize=9)
        ax.set_yticks(positions, ("2C", "3C", "R2.5", "Весь тест"))
        ax.set_ylim(len(regimes) - .5, -.5)
        ax.set_xlim(0, maximum * 1.20)
        ax.axhline(2.5, color=GRID, linewidth=1)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        metric_axis(ax, unit)
    title(fig, "Оценка SoH по режимам XJTU/NCM",
          "Одинаковые батареи и циклы для всех моделей внутри каждого режима.",
          "Весь тест объединяет 2 536 циклов шести ячеек. Адаптация к 3C проверена ретроспективно.", detail_y=.882)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.052, .821),
               frameon=False, ncols=3)
    return fig


def readme_ncm_cell_figure():
    scores = pd.read_csv(RESULTS / "pi_ekan" / "ncm_regime_per_cell.csv")
    cells = scores.cell.drop_duplicates().tolist()
    paper = scores.loc[scores.model.eq("PI-EKAN")].set_index("cell").loc[cells]
    ours = scores.loc[scores.model.eq("ReCharge 3C specialist")].set_index("cell").loc[cells]
    changes = 100 * (1 - ours[["rmse", "mape"]] / paper[["rmse", "mape"]])
    left, right = changes.min().min(), changes.max().max()

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.15, right=.96, top=.75, bottom=.20, wspace=.22)
    for ax, (metric, xlabel) in zip(axes, (("rmse", "Снижение RMSE, %"), ("mape", "Снижение MAPE, %")),
                                    strict=True):
        values = changes[metric]
        bars = ax.barh(cells, values, height=.55, color=[TEAL if value >= 0 else ORANGE for value in values])
        ax.bar_label(bars, labels=[display(value, 1) + "%" for value in values], padding=5, fontsize=10)
        ax.set_ylim(len(cells) - .5, -.5)
        ax.set_xlim(min(0, left) - 11, max(0, right) + 11)
        ax.axvline(0, color=MUTED, lw=1)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        metric_axis(ax, xlabel)

    title(fig, "Изменение ошибки на каждой батарее XJTU/NCM",
          "ReCharge с 3C-адаптацией в сравнении с архивным ансамблем IAW-PI-EKAN.",
          "Справа от нуля ошибка ReCharge ниже, слева — выше. Проценты рассчитаны относительно IAW-PI-EKAN.", detail_y=.875)
    return fig


def article_figure(table):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 7.2), sharey=True)
    fig.subplots_adjust(left=.135, right=.966, top=.807, bottom=.135, wspace=.20)
    marks = (
        ("paper_min", "Минимум таблицы", "D", ORANGE, -.20, False),
        ("paper_opt", "PIKAN Opt из статьи", "o", PURPLE, 0, False),
        ("author", "ReCharge · устойчивый ансамбль", "o", TEAL, .20, True),
    )
    for ax, key, unit in zip(axes, ("rmse", "mape"), ("RMSE, п.п. SoH", "MAPE, %"), strict=True):
        cohort_axis(ax, table)
        ys = np.arange(len(table))
        for y in np.flatnonzero(table.both_below_table):
            ax.axhspan(y - .47, y + .47, color="#edf7f3", zorder=-1)
        for prefix, _, marker, color, offset, filled in marks:
            ax.scatter(table[f"{prefix}_{key}"], ys + offset, marker=marker, s=47, linewidths=1.55,
                       facecolors=color if filled else "white", edgecolors=color, zorder=3)
        upper = float(table[[f"{m[0]}_{key}" for m in marks]].max().max())
        ax.set_xlim(0, upper * 1.13)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: display(v, 2).rstrip("0").rstrip(",")))
        metric_axis(ax, unit)
    legend = [Line2D([], [], ls="", marker=m, markerfacecolor=c if f else "white", markeredgecolor=c,
                     markeredgewidth=1.5, markersize=7, label=name) for _, name, m, c, _, f in marks]
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(.5, .856), ncols=3, frameon=False,
               columnspacing=2.4)
    count = int(table.both_below_table.sum())
    title(fig, "ReCharge и PIKAN на тестовых группах таблицы 7.1",
          f"Ошибки рассчитаны по схеме авторов на сопоставленных циклах. Обе метрики ниже минимумов в {count} из 11 групп.",
          "Зелёный фон отмечает группы, где обе ошибки ниже минимумов таблицы. Минимумы взяты отдельно для RMSE и MAPE.")
    return fig


def improvement_figure(table):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.8), sharey=True)
    fig.subplots_adjust(left=.136, right=.965, top=.83, bottom=.145, wspace=.20)
    lower = min(-1., float(table[["change_rmse_pct", "change_mape_pct"]].min().min()))
    upper = max(2., float(table[["change_rmse_pct", "change_mape_pct"]].max().max()))
    for ax, key in zip(axes, ("rmse", "mape"), strict=True):
        cohort_axis(ax, table)
        xs = table[f"change_{key}_pct"]
        ys = np.arange(len(table))
        colors = np.where(xs < -1e-7, TEAL, np.where(xs > 1e-7, ORANGE, "#bac8cd"))
        ax.axvline(0, color="#89a0a9", lw=1.1, zorder=1)
        ax.hlines(ys, 0, xs, lw=2.8, colors=colors, zorder=2)
        ax.scatter(xs, ys, c=colors, s=37, zorder=3)
        ax.set_xlim(lower * 1.25, upper * 1.5)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: display(v, 0)))
        for y, value in enumerate(xs):
            if abs(value) >= 1e-7:
                digits = 2 if abs(value) < 1 else 1
                ax.annotate(f"{display(value, digits)}%", (value, y), xytext=(-8 if value < 0 else 8, 0),
                            textcoords="offset points", ha="right" if value < 0 else "left", va="center",
                            color=INK, fontsize=9, annotation_clip=False)
        metric_axis(ax, f"Изменение {key.upper()}, %")
    change = table[["change_rmse_pct", "change_mape_pct"]]
    improved = int(change.lt(-1e-7).all(axis=1).sum())
    equal = int(change.abs().le(1e-7).all(axis=1).sum())
    title(fig, "Эффект нового ансамбля на всех тестовых циклах",
          "Относительное изменение ошибки против прежнего ансамбля. Значения левее нуля соответствуют снижению ошибки.",
          f"Групп с улучшением обеих метрик — {improved}. Групп с совпадающими метриками — {equal}.")
    return fig


def traces_figure(traces):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.1), sharex="col", sharey="row", height_ratios=[3, 1.25])
    fig.subplots_adjust(left=.095, right=.968, top=.780, bottom=.145, wspace=.18, hspace=.17)
    styles = (("measured", "Измеренный SoH", INK, "-", 2.0),
              ("previous", "Прежний ансамбль", ORANGE, "--", 1.4),
              ("current", "Новый ансамбль", TEAL, "-", 1.6))
    for column, label in enumerate(TRACE_COHORTS):
        block = traces.loc[traces.label.eq(label)]
        ax, residual = axes[:, column]
        ax.set_title(f"{label.replace('_', ' ')} · {block.cell.iloc[0]}", loc="left", fontsize=11.5, fontweight="bold", pad=9)
        for key, _, color, pattern, width in styles:
            z = 3 if key == "previous" else 2
            ax.plot(block.cycle, block[key], color=color, lw=width, ls=pattern, zorder=z)
            if key != "measured":
                residual.plot(block.cycle, block[key] - block.measured, color=color, lw=1.25, ls=pattern, zorder=z)
        residual.axhline(0, color="#89a0a9", lw=.9)
        residual.set_xlabel("Номер цикла")
        for pane in (ax, residual):
            pane.grid(axis="y", color=GRID, lw=.8)
            pane.spines[["top", "right", "left"]].set_visible(False)
            pane.spines["bottom"].set_color(GRID)
            pane.tick_params(length=0)
            pane.yaxis.set_major_formatter(FuncFormatter(lambda v, _: display(v, 1).rstrip("0").rstrip(",")))
    axes[0, 0].set_ylabel("SoH, %")
    axes[1, 0].set_ylabel("Ошибка, п.п.")
    legend = [Line2D([], [], color=c, lw=w, ls=s, label=name) for _, name, c, s, w in styles]
    fig.legend(handles=legend, loc="center", bbox_to_anchor=(.5, .855), ncols=3, frameon=False)
    title(fig, "Как ансамбль отслеживает деградацию",
          "Одна тестовая ячейка на группу. В нижних панелях показана разность между оценкой модели и измерением.",
          "Для каждой группы показан первый файл тестовой батареи по имени. Метрики в сводной таблице учитывают все батареи.")
    return fig


def write_report(table):
    def pair(row, prefix):
        return f"{display(row[f'{prefix}_rmse'])} / {display(row[f'{prefix}_mape'])}"

    rows = [
        "# ReCharge и PIKAN. Сравнение на 11 тестовых группах",
        "",
        "Во всех таблицах первая метрика — RMSE в п.п. SoH, вторая — MAPE в %.",
        "Состав нового ансамбля выбран по валидации с проверкой устойчивости весов.",
        "",
        "## Сравнение с таблицей 7.1",
        "",
        f"Ошибки ReCharge рассчитаны на сопоставленных тестовых циклах по методике авторов. "
        f"Источник ориентиров — [таблица авторов]({PAPER_SOURCE}).",
        "",
        "| Группа | ReCharge | PIKAN Opt из статьи | Минимумы таблицы | Победа по обеим |",
        "|---|---:|---:|---:|:---:|",
    ]
    for row in table.to_dict("records"):
        mark = "Да" if row["both_below_table"] else "—"
        rows.append(f"| {row['label'].replace('_', ' ')} | {pair(row, 'author')} | "
                    f"{pair(row, 'paper_opt')} | {pair(row, 'paper_min')} | {mark} |")
    rows.extend([
        "",
        f"Обе метрики ниже опубликованных минимумов в **{int(table.both_below_table.sum())} из 11 групп**. "
        "Минимумы берутся отдельно по каждой метрике. В авторском расчёте MAPE используется прогноз в знаменателе.",
        "",
        "![Метрики на сопоставленных тестовых циклах](../Figures/table71_comparison.webp)",
        "",
        "## Прежний и новый ансамбли на всех тестовых циклах",
        "",
        "Метрики усреднены по батареям. Для MAPE в знаменателе используется измеренный SoH.",
        "",
        "| Группа | Прежний ансамбль | Новый ансамбль | Батарей | Циклов |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in table.to_dict("records"):
        rows.append(f"| {row['label'].replace('_', ' ')} | {pair(row, 'previous_full')} | "
                    f"{pair(row, 'full')} | {row['test_cells']} | {row['full_rows']} |")
    rows.extend([
        "",
        "![Изменение ошибок по всем тестовым циклам](../Figures/test_error_change.webp)",
        "",
        "![Оценки SoH и измерения на двух тестовых батареях](../Figures/test_soh_traces.webp)",
        "",
        "[Сводная таблица CSV](benchmark_table71.csv) · [Данные для графиков SoH](test_traces.csv.gz)",
    ])
    (RESULTS / "benchmark_table71.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_readme_figures():
    table = load_readme_comparison()
    with paper_style():
        figures = {
            "readme_liu": readme_liu_figure(table),
            "readme_ncm_regimes": readme_ncm_regime_figure(),
            "readme_ncm_cells": readme_ncm_cell_figure(),
        }
        for name, figure in figures.items():
            figure.savefig(FIGURES / f"{name}.png", facecolor="white")
            plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--traces-from", type=Path, help="Regenerate test traces from a local artifacts directory.")
    mode.add_argument("--readme", action="store_true", help="Refresh the README tables and benchmark figures.")
    mode.add_argument("--readme-figures", action="store_true", help="Only render the current README benchmark figures.")
    mode.add_argument("--modes", action="store_true", help="Plot the fixed HistGB online/offline comparison.")
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)
    if args.modes:
        with paper_style():
            figure = input_availability_figure()
            figure.savefig(FIGURES / "mode_ablation.png", facecolor="white", bbox_inches="tight")
            plt.close(figure)
        return
    if args.readme or args.readme_figures:
        if args.readme:
            write_readme_comparison()
        write_readme_figures()
        return

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.3, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.titlecolor": INK, "svg.hashsalt": "recharge-soh"})
    table = load_comparison()
    if args.traces_from is not None:
        export_test_traces(args.traces_from, table)
    traces = pd.read_csv(RESULTS / "test_traces.csv.gz")
    assert set(traces.label) == set(TRACE_COHORTS) and np.isfinite(traces[["measured", "previous", "current"]]).all().all()
    columns = ["label", "test_cells", "matched_rows", "full_rows", "author_rmse", "author_mape",
               "paper_opt_rmse", "paper_opt_mape", "paper_min_rmse", "paper_min_mape", "both_below_table",
               "previous_full_rmse", "previous_full_mape", "full_rmse", "full_mape", "change_rmse_pct", "change_mape_pct"]
    table[columns].to_csv(RESULTS / "benchmark_table71.csv", index=False, float_format="%.9f")
    write_report(table)
    for name, figure in (("table71_comparison", article_figure(table)),
                         ("test_error_change", improvement_figure(table)), ("test_soh_traces", traces_figure(traces))):
        figure.savefig(FIGURES / f"{name}.png", dpi=230, facecolor="white")
        figure.savefig(FIGURES / f"{name}.webp", dpi=230, facecolor="white",
                       pil_kwargs={"lossless": True, "exact": True, "method": 6})
        vector = StringIO()
        figure.savefig(vector, format="svg", metadata={"Date": None})
        svg = "\n".join(line.rstrip() for line in vector.getvalue().splitlines()) + "\n"
        (FIGURES / f"{name}.svg").write_text(svg, encoding="utf-8", newline="\n")
        plt.close(figure)
    print(table[columns].round(4).to_string(index=False))


def input_availability_figure():
    scores = pd.read_csv(RESULTS / "architecture_search/mode_ablation.csv")
    alternatives = [("online", "offline"), ("offline", "online"), ("offline", "offline")]
    labels = ["Возраст\noffline", "Сигналы\noffline", "Полный\noffline"]
    groups = scores.group.drop_duplicates()
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.4), sharey=True, layout="constrained")
    fig.suptitle("Изменение ошибки HistGB относительно online, %", fontsize=15, fontweight="bold")
    palette = LinearSegmentedColormap.from_list("mode_ablation", ["#b44234", "#f7f7f7", "#087d76"])
    deltas = {}
    for label, column in (("RMSE", "macro_rmse_pp"), ("MAPE", "macro_mape_pct")):
        values = scores.pivot(index="group", columns=["sensor_protocol", "age_protocol"], values=column).loc[groups]
        deltas[label] = (100 * (1 - values[alternatives].div(values["online", "online"], axis=0))).to_numpy()
    limit = max(1, *(np.abs(delta).max() for delta in deltas.values()))
    norm = TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit)
    for ax, (title, delta) in zip(axes, deltas.items(), strict=True):
        ax.imshow(delta, cmap=palette, norm=norm, aspect="auto")
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(groups)), groups.str.replace("_", " "))
        ax.minorticks_off()
        ax.tick_params(length=0, pad=5)
        for (row, col), value in np.ndenumerate(delta):
            foreground = "white" if abs(norm(value) - 0.5) > 0.31 else INK
            ax.text(col, row, f"{value:+.0f}%", ha="center", va="center", color=foreground)
        ax.set_xlabel("Плюс означает снижение ошибки", labelpad=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    return fig
