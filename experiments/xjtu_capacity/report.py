"""Render validation comparisons for every model and every candidate change."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from experiments.xjtu_capacity.evaluate import RESULTS
from experiments.xjtu_pooled_physics.report import LABELS, number
from soh.release.plot_style import paper_style

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setting(name, variant):
    if variant == "960centres":
        return "960 центров"
    if variant in ("full", "all_rows"):
        return "все обучающие циклы фолда"
    if variant == "rotating_pairs":
        return "повторная выборка 512 пар каждую эпоху"
    if variant == "wide":
        if name in ("rbf_trend", "pi_rbf_trend"):
            return "480 центров"
        if "exposure" in name:
            return "16 состояний нагрузки"
        if "gru" in name:
            return "ширина 64"
        if "transformer" in name:
            return "ширина 48"
        return "шире сеть оценки SoH (×1,5)"
    if variant == "hidden24":
        return "24 нейрона, 8 состояний нагрузки"
    if "_ctx_e" in variant:
        rows, estimators = variant.split("_ctx_e")
        return f"{'весь фолд' if rows == 'all' else rows + ' циклов'}, {estimators} оценки TabPFN"
    if name.startswith("filter") and variant in ("40x24", "80x48"):
        return "слои " + variant.replace("x", " → ")
    if name == "filter_catboost" and variant.startswith("d"):
        return "глубина " + variant[1:]
    for prefix, title in (("leaves", "листьев"), ("depth", "глубина"), ("alpha", "α"), ("width", "ширина")):
        if variant.startswith(prefix):
            return title + " " + variant[len(prefix):].replace(".", ",")
    return variant


def pair(row, prefix):
    return " / ".join(number(row[f"{prefix}_{m}"]) for m in ("rmse_pp", "mape_pct"))


def show_change(value):
    return f"{value:+.2f}%".replace(".", ",").replace("-", "−")


def make_report(output):
    summary = pd.read_csv(output / "comparison.csv")
    recipe = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    active = summary.loc[(summary.shared_weight > 0) & (summary.variant != "baseline")]
    active = active.sort_values(["shared_weight", "model", "variant"], ascending=[False, True, True])
    lines = ["# Размер моделей и объём обучения на объединённом XJTU", "",
             "В таблицах приведены ошибки валидации для шести режимов XJTU. "
             "Валидация охватывает 42 ячейки и 17 559 циклов. RMSE измеряется в процентных пунктах SoH, MAPE — в процентах. "
             "Сначала по всем валидационным циклам каждого режима вычисляется пара ошибок, затем шесть режимов усредняются с равным весом.", "",
             "## Изменение одной модели в едином ансамбле", "",
             "Базовая смесь была выбрана на этой же валидации. Для каждого опыта заменён прогноз только указанной модели "
             "при сохранении прежней доли. Положительное снижение означает улучшение. Числа базовой схемы и результат "
             "одновременной замены компонентов приведены под таблицей.", "",
             "| Компонент | Вес | Изменение | Валидация ансамбля RMSE / MAPE | Снижение RMSE | Снижение MAPE |",
             "|---|---:|---|---:|---:|---:|"]
    for row in active.itertuples(index=False):
        lines.append(f"| {LABELS[row.model]} | {row.shared_weight:.0%} | {setting(row.model, row.variant)} | "
                     f"{number(row.shared_rmse_pp)} / {number(row.shared_mape_pct)} | "
                     f"{show_change(row.gain_pct_shared_rmse_pp)} | {show_change(row.gain_pct_shared_mape_pct)} |")
    before, after = recipe["baseline"], recipe["selected"]
    composition = ", ".join(f"{LABELS[n]} {w:.0%} ({'исходный вариант' if recipe['variants'][n] == 'baseline' else setting(n,recipe['variants'][n])})"
                            for n, w in sorted(recipe["weights"].items(), key=lambda item: -item[1]))
    lines += ["", f"Исходный ансамбль дал **{number(before['rmse_pp'])} / {number(before['mape_pct'])}**. "
              f"После совместного выбора вариантов на валидации получили **{number(after['rmse_pp'])} / {number(after['mape_pct'])}**. "
              f"Проверили {recipe['combinations']} сочетаний. Выбранный состав — {composition}. "
              "Критерий минимизирует большее из двух отношений к исходным валидационным ошибкам. "
              "Это оценка на данных выбора вариантов. Внешний тест в этом опыте закрыт.", "",
              "![Вклад замен в едином ансамбле](results/component_changes.png)", "",
              "| Режим | Исходный ансамбль RMSE / MAPE | Выбранный вариант RMSE / MAPE | Снижение RMSE | Снижение MAPE | Обе ошибки ниже, ячеек |",
              "|---|---:|---:|---:|---:|---:|"]
    for _, row in pd.read_csv(output / "selected_by_group.csv").iterrows():
        lines.append(f"| {row['group']} | {pair(row, 'baseline')} | {pair(row, 'selected')} | "
                     f"{show_change(row.gain_pct_rmse_pp)} | {show_change(row.gain_pct_mape_pct)} | "
                     f"{row.cells_better_both} из {row.cells_total} |")
    lines += ["", "## Все 27 одиночных моделей", "",
              "Для каждой модели выбрали вариант с наименьшим значением большего из отношений RMSE и MAPE к исходному уровню этой модели. "
              "Среди вариантов присутствует исходный. Если его сохранили, ни одна проверенная альтернатива не снизила обе средние ошибки сразу.", "",
              "![Влияние изменений на обе ошибки одиночных моделей](results/single_model_changes.png)", "",
              "| Модель | Исходная RMSE / MAPE | Вариант на валидации | Его RMSE / MAPE |",
              "|---|---:|---|---:|"]
    for name, candidates in summary.groupby("model", sort=True):
        baseline = candidates.loc[candidates.variant == "baseline"].iloc[0]
        columns = ["single_rmse_pp", "single_mape_pct"]
        score = candidates[columns].div(baseline[columns].astype(float)).max(axis=1)
        row = candidates.loc[score.idxmin()] if score.min() < 1 - 1e-12 else baseline
        label = "исходный" if row.variant == "baseline" else setting(name, row.variant)
        lines.append(f"| {LABELS[name]} | {pair(baseline, 'single')} | {label} | {pair(row, 'single')} |")
    lines += ["", "<details>", "<summary>Все проверенные варианты одиночных моделей и выигрыши по режимам</summary>", "",
              "Каждая строка сопоставляет два варианта одной модели на одних и тех же валидационных циклах. "
              "В опытах с Ridge менялась сила регуляризации, у предобученной TabPFN — размер контекста или число внутренних оценок.", "",
              "| Модель | Исходная RMSE / MAPE | Что меняли | Новая RMSE / MAPE | Снижение RMSE | Снижение MAPE | Обе ошибки ниже, режимов из 6 |",
              "|---|---:|---|---:|---:|---:|---:|"]
    for name, candidates in summary.groupby("model", sort=True):
        baseline = candidates.loc[candidates.variant == "baseline"].iloc[0]
        for _, row in candidates.loc[candidates.variant != "baseline"].iterrows():
            lines.append(f"| {LABELS[name]} | {pair(baseline, 'single')} | {setting(name,row.variant)} | {pair(row,'single')} | "
                         f"{show_change(row.gain_pct_single_rmse_pp)} | {show_change(row.gain_pct_single_mape_pct)} | {int(row.groups_better_both)} |")
    lines.extend(["", "</details>", "", "[Ошибки по каждому режиму и замены с групповыми весами](results/by_group.csv) · "
                  "[Все средние](results/comparison.csv) · [Состав и критерий выбора](results/selection.json)."])
    (output.parent / "TABLES.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return active


def chart(active, filename):
    labels = [LABELS[r.model] + " · " + setting(r.model, r.variant) for r in active.itertuples()]
    heights = np.arange(len(labels))
    with paper_style():
        fig, ax = plt.subplots(figsize=(10.5, max(5, .37*len(labels)+1.8)))
        for metric, color, marker, offset in (("rmse_pp", "#1a6975", "o", -.10), ("mape_pct", "#9d5328", "D", .10)):
            ax.scatter(active["gain_pct_shared_"+metric], heights+offset, color=color,
                       s=31, marker=marker, label="RMSE" if metric == "rmse_pp" else "MAPE")
        ax.axvline(0, color="#555555", lw=.85)
        ax.set_yticks(heights, labels)
        ax.set_ylim(len(labels)-.5, -.6)
        ax.set_xlabel("Снижение ошибки ансамбля относительно исходного варианта, %")
        ax.set_title("Замена одного компонента при фиксированных весах", loc="left", pad=12)
        ax.grid(axis="x", alpha=.22)
        ax.tick_params(axis="y", which="both", left=False, right=False)
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.14), ncol=2, frameon=False)
        fig.subplots_adjust(left=.42, right=.97, top=.91, bottom=.20)
        fig.savefig(filename, dpi=185, bbox_inches="tight")
        plt.close(fig)


def single_model_chart(output):
    results = pd.read_csv(output / "comparison.csv")
    alternatives = results.loc[results.variant != "baseline"].copy()
    more_data = {"full", "all_rows", "rotating_pairs", "4096_ctx_e2", "all_ctx_e2"}
    alternatives["more_data"] = alternatives.variant.isin(more_data)
    alternatives["gain"] = alternatives[["gain_pct_single_rmse_pp", "gain_pct_single_mape_pct"]].min(axis=1)
    grid = alternatives.pivot_table(index="model", columns="more_data", values="gain", aggfunc="max")
    grid = grid.reindex(index=list(LABELS), columns=[False, True])
    values = grid.to_numpy()
    with paper_style():
        fig, ax = plt.subplots(figsize=(7.1, 9.2))
        cmap = plt.get_cmap("RdBu").copy()
        cmap.set_bad("#eeeeee")
        ax.imshow(values, cmap=cmap, vmin=-25, vmax=25, aspect="auto")
        ax.set_xticks([0, 1], ["Настройка модели", "Больше циклов / пар"])
        ax.set_yticks(range(len(grid)), [LABELS[n] for n in grid.index])
        ax.xaxis.tick_top()
        ax.tick_params(axis="both", which="both", length=0, pad=5)
        ax.set_xticks([.5], minor=True)
        ax.set_yticks(np.arange(len(grid)-1)+.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=.8)
        for i, row in enumerate(values):
            for j, value in enumerate(row):
                precision = 2 if abs(value) < .05 else 1
                label = "—" if np.isnan(value) else f"{value:+.{precision}f}%".replace(".", ",").replace("-", "−")
                color = "white" if np.isfinite(value) and abs(value) >= 16 else "#222222"
                ax.text(j, i, label, ha="center", va="center", fontsize=9, color=color)
        fig.suptitle("Где снизились обе ошибки отдельной модели", fontsize=13, y=.989)
        fig.text(.5, .033, "Меньший из двух выигрышей по RMSE и MAPE относительно исходной модели.\n"
                 "В каждой ячейке выбран лучший из проверенных вариантов. Прочерк — опыт не проводился.",
                 ha="center", va="center", fontsize=8)
        fig.subplots_adjust(left=.385, right=.985, bottom=.07, top=.932)
        fig.savefig(output / "single_model_changes.png", dpi=155, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    chart(make_report(args.results), args.results / "component_changes.png")
    single_model_chart(args.results)
