"""Summarize frozen XJTU transfer experiments and render the article comparisons."""

import json

import numpy as np
import pandas as pd

from soh.constants import (
    XJTU_BATCH_IMPROVEMENT_GROUPS as GROUPS,
    XJTU_BATCH_IMPROVEMENT_TRACKS as TRACKS,
    XJTU_TRANSFER_PHYSICS_CV_MODELS as CV_MODELS,
    XJTU_TRANSFER_PHYSICS_OUT as OUT,
)


def plot_comparison(table):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12.4, 7.7), sharex=True, layout="constrained")
    positions = np.arange(len(GROUPS))
    series = (("incumbent", "Исходный ансамбль", "#728199"),
              ("best_validation", "Новый ансамбль", "#16747A"),
              ("tuned_pikan", "Настроенный PIKAN Opt", "#8B409B"))
    for row, (track, title) in enumerate(zip(TRACKS, ("Оценка в текущем цикле", "Полная история"), strict=True)):
        data = table.loc[table.track.eq(track)]
        for column, (metric, units) in enumerate((("rmse", "RMSE, п.п."), ("mape", "MAPE, %"))):
            axis = axes[row, column]
            metric_col = f"author_{metric}"
            for offset, (key, label, color) in enumerate(series, start=-1):
                values = data.loc[data.recipe.eq(key)].set_index("label")[metric_col].reindex(GROUPS)
                if values.notna().any():
                    axis.bar(positions + offset * .20, values, width=.18, label=label, color=color)
            ref = data.loc[data.recipe.eq("incumbent")].set_index("label")[f"table_{metric}"].reindex(GROUPS)
            axis.scatter(positions, ref, color="#353B45", marker="_", s=330, lw=2.2,
                         label="Минимум статьи", zorder=4)
            axis.set(ylabel=units, ylim=(0, None))
            axis.set_title(title, loc="left", color="#22262C", fontsize=11)
            axis.set_xticks(positions, [name.removeprefix("XJTU_") for name in GROUPS])
            axis.grid(axis="y", color="#DBE0E6", lw=.7)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    figure.suptitle("SoH на XJTU · шесть батчей, расчёт метрик по статье", fontsize=15, weight="bold")
    figure.savefig(OUT / "xjtu_article_comparison.png", dpi=175, facecolor="white")
    plt.close(figure)


def benchmark_overview(table):
    groups = [(table, ("incumbent", "best_validation", "tuned_pikan"), "transfer")]
    supplements = {
        "transfer_ablation": ("best_validation",),
        "cv_phase": ("new_blend",),
        "shape_smoothing": ("smooth_pikan", "new_shape_blend"),
        "residual_calibration": tuple(f"{kind}_{name}" for kind in ("offset", "ridge")
                                      for name in ("incumbent", "previous_round", "best_validation", "tuned_pikan")),
        "profile_calibration": tuple(f"{kind}_{name}" for kind in ("age_profile", "sensor_profile")
                                     for name in ("incumbent", "previous_round", "best_validation", "tuned_pikan")),
        "shared_current_pikan": ("shared_pikan", "validated_blend"),
        "b1_seed_ensemble": ("mean_of_three",),
        "b1_mape_selection": ("mape_at_valid_rmse",),
        "b1_robust_loss": ("RelativeHuber", "SmoothedMAPE", "validated_robust_blend"),
    }
    for folder, recipes in supplements.items():
        path = OUT / folder / "comparison.csv"
        if path.exists():
            metrics = pd.read_csv(path)
            if "track" not in metrics:
                metrics["track"] = "retrospective"
            groups.append((metrics, recipes, folder))
    values = pd.concat([metrics.loc[metrics.recipe.isin(recipes)].assign(experiment=experiment)
                        for metrics, recipes, experiment in groups], ignore_index=True)
    required_r = values[["table_rmse", "workbook_rmse"]].min(axis=1)
    required_m = values[["table_mape", "workbook_mape"]].min(axis=1)
    values["worst_metric_ratio"] = np.maximum(values.author_rmse / required_r, values.author_mape / required_m)
    values["below_all_reference_minima"] = values.worst_metric_ratio.lt(1)
    ordered = values.sort_values(["label", "worst_metric_ratio", "author_rmse", "author_mape"])
    ordered.to_csv(OUT / "article_candidates.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    best = ordered.drop_duplicates("label")
    best.to_csv(OUT / "article_overview_by_batch.csv", index=False)
    return best


def plot_article_overview(overview):
    import matplotlib.pyplot as plt

    positions = np.arange(len(overview))
    figure, axis = plt.subplots(figsize=(10.5, 4.6), layout="constrained")
    for offset, metric, color in ((-.17, "rmse", "#176E77"), (.17, "mape", "#8D4EB1")):
        threshold = overview[[f"table_{metric}", f"workbook_{metric}"]].min(axis=1)
        ratio = overview[f"author_{metric}"] / threshold
        bars = axis.bar(positions + offset, ratio, width=.30, color=color, label=metric.upper())
        axis.bar_label(bars, labels=[f"{100 * value:.0f}%" for value in ratio], padding=-14,
                       fontsize=9, color="white", fontweight="bold")
    axis.axhline(1, color="#364257", ls="--", lw=1.3, zorder=0, label="Минимум авторов")
    axis.set_xticks(positions, overview.label.str.replace("XJTU_", "", regex=False))
    axis.set(ylabel="Ошибка / минимум авторов", ylim=(0, 1.19))
    axis.set_title("XJTU · сравнение лучших полученных результатов с авторами", loc="left", weight="bold")
    axis.grid(axis="y", color="#DBE0E6", lw=.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    figure.legend(loc="outside lower center", ncol=3, frameon=False)
    figure.savefig(OUT / "xjtu_article_overview.png", dpi=175, facecolor="white")
    plt.close(figure)


def write_report(manifest):
    tables = []
    for key, digest in manifest.items():
        track, label = key.split("/")
        part = pd.read_csv(OUT / track / label / "all_subset_metrics.csv")
        if not part.locked_sha256.eq(digest).all():
            raise ValueError(f"Selection digest differs for {track}/{label}")
        tables.append(part.assign(track=track))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(OUT / "comparison.csv", index=False)
    overview = benchmark_overview(table)

    def text_pair(row, rmse, mape):
        return f"{row[rmse]:.4f} / {row[mape]:.4f}".replace(".", ",")

    lines = [
        "# Общая модель для шести батчей XJTU",
        "",
        "В таблицах первая метрика — RMSE в п.п. SoH, вторая — MAPE в процентах. "
        "Сравнение со статьёй использует сопоставленные циклы и расчёт авторов. "
        "В нём MAPE нормируется на прогноз, а при расчёте на всех циклах — на фактический SoH.",
        "Оценивается SoH текущего цикла по статистикам измерений во время заряда и доступной истории. "
        "Целевой SoH равен измеренной разрядной ёмкости, делённой на номинал 2 А·ч.",
        "",
        "## Проверка",
        "",
        "- Общие модели обучаются на батареях шести батчей. Для каждого фолда целиком "
        "исключены валидационные батареи всех батчей. Тестовые батареи исключены из всего обучения. "
        "У общих моделей шире обучающий набор, чем у моделей, обученных внутри одного батча.",
        "- Варианты PIKAN Opt обучались с мини-батчем 256. Два сочетания коэффициентов "
        "фиксированы до начала расчёта. Алгоритм выбирает сочетание, снимок и сглаживание по валидации.",
        "- В отдельном ретроспективном режиме доступны относительная длительность ряда и нормализация "
        "по всем измерениям датчиков батареи. Для оценки в текущем цикле эти признаки исключены.",
        "- В ретроспективном режиме также проверены кривые ближайших обучающих батарей "
        "и аппроксимации с первоначальным восстановлением ёмкости и неотрицательным вкладом деградации.",
        "- Для основного ансамбля сравнивались результаты протокола с учётом физических ограничений "
        "и прежние ансамбли. Каждый состав зафиксирован до вычисления тестовых метрик этого раунда. "
        "Те же тестовые батареи уже использовались в прошлых экспериментах. "
        "В каждом батче всего 2–3 тестовые батареи, поэтому ошибки чувствительны к отдельным батареям.",
        "",
        "![Сравнение с минимумами статьи](xjtu_article_comparison.png)",
    ]
    modes = {"causal": "До текущего цикла включительно", "retrospective": "Полная история"}
    lines.extend(["", "## Сравнение с минимумами статьи по батчам", "",
                  "Для каждой строки обе метрики принадлежат одной конфигурации. В обзор попал результат "
                  "с наименьшим из худших отношений RMSE и MAPE к минимумам статьи и файлов авторов. "
                  "Это сводка после нескольких проверок на одном публичном тесте. Для независимой проверки "
                  "итогового выбора нужна новая группа батарей.", "",
                  "| Батч | Вход по времени | Эксперимент | Получилось | Точный минимум авторов | Обе ниже |",
                  "|---|---|---|---:|---:|:---:|"])
    for _, row in overview.iterrows():
        mark = "Да" if row.below_all_reference_minima else "—"
        figures = text_pair(row, "author_rmse", "author_mape")
        reference = text_pair(row, "workbook_rmse", "workbook_mape")
        name = f"{row.experiment} / {row.recipe}"
        lines.append(f"| {row.label} | {modes[row.track]} | {name} | {figures} | {reference} | {mark} |")
    lines.extend(["", "![Ошибки по отношению к минимумам авторов](xjtu_article_overview.png)",
                  "", "Все конфигурации обзора доступны в `article_candidates.csv.gz`."])
    for track, title in zip(TRACKS, ("Только текущие и предыдущие циклы", "Ретроспективный режим"), strict=True):
        rows = table.loc[table.track.eq(track)].set_index(["label", "recipe"])
        lines.extend([
            "", f"## {title}", "",
            "| Батч | Исходный ансамбль | Предыдущий раунд | Новый по валидации | "
            "С проверкой устойчивости | Минимумы статьи |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for label in GROUPS:
            figures = [text_pair(rows.loc[label, name], "author_rmse", "author_mape")
                       for name in ("incumbent", "previous_round", "best_validation", "guarded")]
            limits = text_pair(rows.loc[label, "incumbent"], "table_rmse", "table_mape")
            lines.append(f"| {label} | " + " | ".join([*figures, limits]) + " |")
        lines.extend([
            "",
            "| Батч | Исходный ансамбль на всех циклах | Новый на всех циклах | С проверкой устойчивости |",
            "|---|---:|---:|---:|",
        ])
        for label in GROUPS:
            figures = [text_pair(rows.loc[label, name], "full_rmse", "full_mape")
                       for name in ("incumbent", "best_validation", "guarded")]
            lines.append(f"| {label} | " + " | ".join(figures) + " |")
        if track == "retrospective":
            lines.extend([
                "",
                "| Батч | Настроенный одиночный Opt | Ниже обоих минимумов из файлов авторов |",
                "|---|---:|:---:|",
            ])
            for label in GROUPS:
                row = rows.loc[label, "tuned_pikan"]
                mark = "Да" if row.both_below_workbook else "—"
                lines.append(f"| {label} | {text_pair(row, 'author_rmse', 'author_mape')} | {mark} |")
    ablation = OUT / "transfer_ablation" / "comparison.csv"
    if ablation.is_file():
        rows = pd.read_csv(ablation).set_index(["label", "recipe"])
        lines.extend(["", "## Полная история без нового PIKAN Opt", "",
                      "В ансамблях оставались ранее обученные физически информированные модели.", "",
                      "| Батч | Исходный ансамбль | Новый по валидации | Веса нового ансамбля |",
                      "|---|---:|---:|---|"])
        for label in GROUPS:
            old, new = (rows.loc[label, name] for name in ("incumbent", "best_validation"))
            weights = ", ".join(f"{name} {weight}%" for name, weight in json.loads(new.weights_pct).items())
            lines.append(f"| {label} | {text_pair(old, 'author_rmse', 'author_mape')} | "
                         f"{text_pair(new, 'author_rmse', 'author_mape')} | {weights} |")
    cv_phase = OUT / "cv_phase" / "comparison.csv"
    if cv_phase.is_file():
        rows = pd.read_csv(cv_phase).set_index(["track", "label", "recipe"])
        lines.extend(["", "## Модели участка постоянного напряжения", "",
                      "Сравнивались две модели градиентного бустинга на признаках участка CV. "
                      "В одной модели использовалось ограничение на снижение SoH при росте заряда и длительности CV. "
                      "В ансамбль модель включалась, если на валидации улучшались обе метрики.", "",
                      "| Режим | Батч | Ансамбль без CV-модели | Ансамбль с CV-моделью | Вес CV-модели |",
                      "|---|---|---:|---:|---:|"])
        for track, label in ((track, label) for track in TRACKS for label in GROUPS):
            old, new = (rows.loc[track, label, recipe] for recipe in ("same_bank_without_cv", "new_blend"))
            weight = sum(weight for name, weight in json.loads(new.weights_pct).items() if name in CV_MODELS)
            if weight:
                lines.append(f"| {track} | {label} | {text_pair(old, 'author_rmse', 'author_mape')} | "
                             f"{text_pair(new, 'author_rmse', 'author_mape')} | {weight}% |")
        lines.extend(["", "Для остальных батчей варианты с CV-моделью не прошли отбор по валидации. "
                      "Полные результаты сохранены в `cv_phase/comparison.csv`."])
    plot_comparison(table)
    plot_article_overview(overview)
    (OUT / "xjtu_transfer_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cols = ["label", "track", "recipe", "author_rmse", "author_mape", "full_rmse", "full_mape", "both_below_workbook"]
    print(table[cols].round(5).to_string(index=False), flush=True)
