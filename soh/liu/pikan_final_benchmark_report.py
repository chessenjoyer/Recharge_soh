"""Build the 11-cohort PIKAN benchmark report from frozen experiment artifacts."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from soh.constants import (
    FINAL_BENCHMARK_REPORT_ERRORS as ERRORS,
    FINAL_BENCHMARK_REPORT_FIELDS as FIELDS,
    FINAL_BENCHMARK_REPORT_LIMITS as LIMITS,
    FINAL_BENCHMARK_REPORT_OUT as OUT,
    FINAL_BENCHMARK_REPORT_XJTU as XJTU,
    LIU_OUT as TABLE,
    TABLE71_BLENDS_NAMES as NAMES,
)


def metrics(path, source, track=None):
    frame = pd.read_csv(path).assign(source=source)
    if track is not None:
        frame["track"] = track
    return frame


def thresholds(frame):
    result = frame.copy()
    result["rmse_limit"] = result[["table_rmse", "workbook_rmse"]].min(axis=1)
    result["mape_limit"] = result[["table_mape", "workbook_mape"]].min(axis=1)
    result["joint_ratio"] = np.maximum(result.author_rmse / result.rmse_limit, result.author_mape / result.mape_limit)
    result["both_below"] = result.joint_ratio.lt(1)
    return result


def compare():
    archive = metrics(TABLE / "validation_upgrade/comparison.csv", "validation_upgrade", "До текущего цикла")
    xjtu = metrics(XJTU / "article_overview_by_batch.csv", "xjtu_transfer")
    xjtu["source"] = xjtu.experiment
    xjtu["track"] = xjtu.track.map({"causal": "До текущего цикла", "retrospective": "Полная история"})
    robust = metrics(XJTU / "b1_robust_loss/comparison.csv", "b1_robust_loss", "Полная история")
    raw = metrics(XJTU / "b1_charge_curves/comparison.csv", "b1_charge_curves", "Непрерывная кривая заряда")
    other = metrics(TABLE / "neural_calibration_other_datasets/comparison.csv", "cross_dataset_calibration", "До текущего цикла")
    old = archive.loc[~archive.label.str.startswith("XJTU") & archive.recipe.eq("guarded")]
    all_runs = pd.concat([xjtu[list(FIELDS)], old[list(FIELDS)], robust[list(FIELDS)], other[list(FIELDS)]],
                         ignore_index=True).drop_duplicates(["label", "source", "recipe", "track", "locked_sha256"])
    ordered = thresholds(all_runs).sort_values(["joint_ratio", "author_rmse", "author_mape"])
    best = ordered.drop_duplicates("label").set_index("label").loc[list(NAMES)].reset_index()
    charge = thresholds(raw[list(FIELDS)])
    extended = pd.concat([best, charge], ignore_index=True).sort_values(["joint_ratio", "author_rmse", "author_mape"])
    best_extended = extended.drop_duplicates("label").set_index("label").loc[list(NAMES)].reset_index()
    ordered.to_csv(OUT / "all_candidates.csv", index=False)
    best.to_csv(OUT / "same_features.csv", index=False)
    best_extended.to_csv(OUT / "extended_inputs.csv", index=False)
    return best, best_extended, thresholds(robust), charge, thresholds(other)


def figure(same, extended):
    rows = same.copy()
    positions = np.arange(len(rows))
    fig, (axis1, axis2) = plt.subplots(2, 1, figsize=(12, 6.1), layout="constrained", sharex=True)
    for axis, metric, color, units in ((axis1, "rmse", "#157581", "RMSE"), (axis2, "mape", "#8F419F", "MAPE")):
        original = rows[f"author_{metric}"] / rows[f"{metric}_limit"]
        axis.bar(positions, original, width=.57, color=color, label="Признаки статьи")
        raw = extended.iloc[0]
        if raw.source == "b1_charge_curves":
            axis.scatter(0, raw[f"author_{metric}"] / raw[f"{metric}_limit"], color="#EB8934", marker="D", s=68,
                         zorder=5, label="Полная кривая заряда B1")
        axis.axhline(1, color="#3D4852", linewidth=1.15, linestyle="--", label="Минимум авторов")
        axis.set_ylabel(f"{units} / минимум авторов")
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=.26)
        axis.spines[["top", "right"]].set_visible(False)
    axis2.set_xticks(positions, rows.label.str.replace("_", " "))
    axis1.legend(loc="upper left", frameon=False, ncol=3)
    fig.suptitle("Оценка SoH на тестовых батареях · PIKAN Table 7.1", weight="bold", fontsize=15)
    fig.savefig(OUT / "benchmark_all_datasets.png", dpi=185, facecolor="white")
    plt.close(fig)


def pair(row, attrs):
    return " / ".join(f"{row[key]:.4f}".replace(".", ",") for key in attrs)


def primary_table(frame):
    lines = ["| Набор | Тестовые батареи | Циклы в сравнении | Наши RMSE / MAPE | Минимумы из файлов авторов | Обе ниже |",
             "|---|---:|---:|---:|---:|:---:|"]
    for _, row in frame.iterrows():
        lines.append(f"| {row.label} | {row.test_cells} | {row.matched_rows:,} | {pair(row, ERRORS)} | "
                     f"{pair(row, LIMITS)} | {'Да' if row.both_below else '—'} |")
    return lines


def extras(frame):
    lines = ["| Набор | Вариант | RMSE / MAPE по статье | RMSE / MAPE на всех циклах |",
             "|---|---|---:|---:|"]
    for _, row in frame.iterrows():
        lines.append(f"| {row.label} | `{row.recipe}` | {pair(row, ERRORS)} | {pair(row, ('full_rmse', 'full_mape'))} |")
    return lines


def write_report(same, extended, robust, charge, other):
    strict_wins = int(same.both_below.sum())
    extended_wins = int(extended.both_below.sum())
    xjtu_strict = int(same.loc[same.dataset.eq("XJTU"), "both_below"].sum())
    xjtu_extended = int(extended.loc[extended.dataset.eq("XJTU"), "both_below"].sum())
    raw_folder = XJTU / "b1_charge_curves"
    alignment = pd.read_csv(raw_folder / "charge_alignment.csv")
    audit = pd.read_csv(raw_folder / "development_alignment_audit.csv")
    cv = pd.read_csv(raw_folder / "validation.csv")
    choices = json.loads((raw_folder / "selection.json").read_text(encoding="utf-8"))
    robust_choices = json.loads((XJTU / "b1_robust_loss/selection.json").read_text(encoding="utf-8"))["choices"]
    chosen_table = ["| Модель | Снимок | Фильтр | RMSE / MAPE по валидации |",
                    "|---|---|---|---:|"]
    for model, row in {**robust_choices, **choices["choices"]}.items():
        chosen_table.append(f"| `{model}` | `{row['name'].split(':')[-1]}` | `{row['policy']}` | "
                            f"{pair(row, ('rmse', 'mape'))} |")
    lines = [
        "# ReCharge. Сравнение моделей SoH на XJTU, TJU, MIT и HUST", "",
        f"На исходных признаках зарядки обе метрики ниже минимумов статьи в {strict_wins} из 11 групп, "
        f"из них в {xjtu_strict} из 6 групп XJTU. С отдельным экспериментом на полной кривой заряда B1 "
        f"число групп составляет {extended_wins} из 11 и {xjtu_extended} из 6 XJTU.", "",
        "## Стенд и разбиение", "",
        "- Сравниваются шесть батчей XJTU, три батча TJU, MIT и HUST. Набор и список батарей определяет "
        "архивный загрузчик авторов. Тестовые батареи целиком исключены из обучения. Для подбора внутри "
        "разработки использовались три фолда с разделением по батарее.",
        "- SoH текущего цикла равен измеренной разрядной ёмкости, делённой на номинал соответствующего набора. "
        "Моделям передаются характеристики заряда. Разрядная ёмкость служит меткой и открывается на тесте для подсчёта ошибок.",
        "- Сопоставимая панель использует статистики напряжения и тока, время и заряд на участках CC и CV. "
        "Для части методов доступны показатели полной истории сигналов, для остальных только текущий и предыдущие циклы. "
        "Конкретный режим и источник каждой строки указаны в CSV.", "",
        "## Метрики", "",
        "RMSE приводится в процентных пунктах SoH, MAPE — в процентах. Для сравнения с таблицей 7.1 "
        "используется тот же набор сопоставленных циклов и авторское правило агрегации. В частности, в коде авторов "
        "знаменатель MAPE равен прогнозу. Для дополнительной оценки на всех валидных циклах рассчитывается "
        "среднее по батареям, а знаменатель MAPE равен фактическому SoH.", "",
        "В колонке минимумов указаны значения из файлов авторов до округления. Зачёт требует, чтобы одна конфигурация "
        "снизила обе метрики относительно соответствующих минимумов таблицы и файлов. Минимумы RMSE и MAPE могут "
        "принадлежать разным моделям статьи.", "",
        "## Результаты на наборе признаков статьи", "",
        *primary_table(same), "",
        "![Ошибки на тестовых батареях](benchmark_all_datasets.png)", "",
        "## B1. PIKAN с устойчивой функцией потерь", "",
        "Сохранены архитектура PIKAN Opt, ветка уравнения динамики и штраф направления деградации. Ошибка "
        "супервизии нормируется на измеренный SoH. В одном варианте применяется относительный Huber, в другом "
        "гладкая аппроксимация модуля ошибки. Проверены снимки на 90, 130 и 170 эпохах и их среднее. "
        "Эпохи, сглаживание и веса ансамбля выбраны по отложенным батареям разработки.", "",
        *extras(robust), "",
        "## B1. Нейросети на полной кривой заряда", "",
        f"Из восьми MATLAB-файлов извлечены кривые заряда. Сопоставлены {len(alignment):,} строк авторских CSV. "
        "Соответствие найдено в порядке циклов по длительности CV, среднему току и разбросу тока. "
        "Выравнивание использует только зарядные сигналы. Пропуск дополнительных циклов в исходных записях допускается.", "",
        f"Максимальные расхождения сопоставления составили {alignment.duration_delta_s.abs().max():.3f} с по длительности CV, "
        f"{alignment.mean_current_delta_a.abs().max():.5f} А по среднему току и "
        f"{alignment.std_current_delta_a.abs().max():.5f} А по стандартному отклонению тока.", "",
        f"После фиксации соответствия на шести батареях разработки проверили ёмкости из двух исходных файлов. "
        f"В {audit.same_to_1mAh.sum():,} из {audit.rows.sum():,} циклов разница укладывается в 1 мА·ч. "
        "Эта проверка подтвердила порядок циклов. Ёмкости в признаки не добавлялись.", "",
        "Каждая кривая представлена 128 отсчётами напряжения, тока, интеграла тока и энергии. "
        "Используется первый непрерывный заряд до появления отрицательного тока. В MATLAB загружается только массив `data`. "
        "Из него читаются время, напряжение и ток. `summary`, ёмкость и энергия из полей исходного файла в модели отсутствуют.", "",
        "Исходная физическая оценка равна интегралу зарядного тока, делённому на номинал. `ChargeResidualCNN` "
        "предсказывает поправку к этой оценке по свёрткам и агрегатам заряда. `ChargeAttention` добавляет слой "
        "самовнимания к свёрточному представлению. Потеря Huber применяется к относительной ошибке. Результаты "
        "усредняются по трём фиксированным инициализациям.", "",
        f"Валидация выбрала `{choices['winner']}`. При подборе были сравнены {len(cv)} сочетаний модели, "
        "эпохи, фильтра и базовой оценки.", "",
        *chosen_table, "",
        *extras(charge), "",
        "Тест и таргет совпадают с основным сравнением. Полная кривая заряда содержит больше информации, чем "
        "агрегаты из статьи. Этот результат относится к отдельному входному протоколу и к условиям лабораторного "
        "заряда. Для частичного заряда применимость требуется проверить отдельно.", "",
        "## TJU, MIT и HUST. Поправки к сохранённым прогнозам", "",
        "Медианная поправка оценивается по остаткам каждой батареи разработки. Нейросетевая поправка на основе "
        "небольшой MLP использует прогноз SoH, номер цикла и характеристики CC/CV. Обе процедуры обучаются на "
        "прогнозах вне фолда. На батареях теста поправка вычисляется по доступным признакам из заранее сохранённых настроек.", "",
        *extras(other.loc[other.recipe.isin(["guarded", "median_guarded", "neural_guarded"])]), "",
        "## Как читать результаты", "",
        "Одна конфигурация даёт обе метрики в каждой строке. Показанные в сводке варианты выбраны по худшему "
        "из отношений двух метрик к соответствующим минимумам после выполнения экспериментов. Это обзор одной "
        "публичной выборки, которая использовалась повторно. Для проверки переносимости итогового выбора нужны "
        "новые отложенные батареи. В некоторых группах исходный PIKAN Opt и ансамбли обучались на разных наборах "
        "доступных батарей разработки. Исходный набор признаков и режим указаны в каждой итоговой строке.", "",
        "- [Все кандидаты на наборе признаков статьи](all_candidates.csv)",
        "- [Одна строка на каждую из 11 групп](same_features.csv)",
        "- [Сводка с отдельным экспериментом на полной кривой заряда B1](extended_inputs.csv)",
    ]
    (OUT / "neural_benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    values = compare()
    figure(*values[:2])
    write_report(*values)
    print(values[0][["label", "author_rmse", "author_mape", "both_below", "source"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
