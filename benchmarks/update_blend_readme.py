"""Render or verify the SoH comparisons in the README from the released result tables."""

import argparse
import json

import numpy as np
import pandas as pd

from soh.constants import MAX_ENSEMBLE_MODELS, PROJECT_ROOT, PROCESSED_RESULTS
from soh.metrics import pool_error_summaries
from soh.release.xjtu_readme import update_block, update_xjtu_readmes
from soh.peng.ensemble import component_count
from soh.yohannes.chemistry_data import FOLDERS as YOHANNES_DATASETS
from results_analysis_code.article_tables import article_blends, article_tables, blend_text, number, peng_cohort
from results_analysis_code import published_table as publication
from results_analysis_code.paper_selection import SELECTION


REPORT_SECTIONS = {
    "Online": [
        ("Peng · online", "Peng · GBDT / TabPFN"),
        ("Liu PIKAN · online", "Liu · PIKAN"),
        ("Wang PINN · online", "Wang · PINN4SOH"),
        ("Zhao PGKAN · online", "Zhao · PGKAN"),
        ("Yohannes · online · до заряда", "Yohannes · PI-EKAN, до заряда"),
        ("Yohannes · online · после заряда", "Yohannes · PI-EKAN, после заряда"),
    ],
    "Offline": [
        ("Liu PIKAN · offline", "Liu · PIKAN"),
        ("Wang PINN · offline", "Wang · PINN4SOH"),
        ("Yohannes · offline · среднее ошибок", "Yohannes · PI-EKAN"),
    ],
}

GROUP_ANCHORS = {
    "Peng · online": "peng-online",
    "Liu PIKAN · online": "liu-online",
    "Wang PINN · online": "wang-online",
    "Zhao PGKAN · online": "zhao-online",
    "Yohannes · online · до заряда": "yohannes-online-before-charge",
    "Yohannes · online · после заряда": "yohannes-online-after-charge",
    "Liu PIKAN · offline": "liu-offline",
    "Wang PINN · offline": "wang-offline",
    "Yohannes · offline · среднее ошибок": "yohannes-offline",
}


def mark_lowest(*cells):
    """Highlight the lowest displayed value for each available metric."""
    parts = [cell.split(" / ") for cell in cells]
    for i in range(max(map(len, parts), default=0)):
        values = {j: float(row[i].replace(",", ".")) for j, row in enumerate(parts) if i < len(row)}
        if len(set(values.values())) > 1:
            best = min(values.values())
            for j, value in values.items():
                if value == best:
                    parts[j][i] = f"**{parts[j][i]}**"
    return [" / ".join(row) for row in parts]


def validation_cells(row, methods):
    """Rank the locally evaluated models on the same validation split."""
    pairs = {}
    for method in methods:
        scores = [row.get(f"{method}_val_{metric}", np.nan) for metric in ("rmse", "mape")]
        if np.isfinite(scores).all():
            pairs[method] = " / ".join(publication.decimal(v, 4) for v in scores)
        elif any(np.isfinite(scores)):
            raise ValueError(f"Incomplete RMSE / MAPE pair for {method}")
    ranked = dict(zip(pairs, mark_lowest(*pairs.values()), strict=True))
    return [ranked.get(method, "—") for method in methods]


def overall_scores(groups):
    """Pool cycles for validation and weight groups equally for testing."""
    counts = groups.validation_rows.to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError("Missing validation cycle counts")
    total = groups.mean(numeric_only=True, skipna=False)
    for column in groups.filter(regex="_val_rmse$"):
        mate = column.removesuffix("_rmse") + "_mape"
        parts = pd.DataFrame({"rows": counts, "rmse_pp": groups[column], "mape_pct": groups[mate]})
        if np.isfinite(parts).all().all():
            pooled = pool_error_summaries(parts)
            total[column], total[mate] = pooled.rmse_pp, pooled.mape_pct
    return total


def article_cells(row, *methods):
    """Return one (validation, test) pair per column group, starting with the paper."""
    test = publication.tests(row, methods)
    for method in methods:
        scores = [row.get(f"{method}_{metric}", np.nan) for metric in ("rmse", "mape")]
        if any(np.isfinite(scores)) and not np.isfinite(scores).all():
            raise ValueError(f"Incomplete RMSE / MAPE pair for {method}")
    published_val = [row.get(k, np.nan) for k in ("paper_val_rmse_pp", "paper_val_mape_pct")]
    val = (" / ".join(publication.decimal(v, 4) if pd.notna(v) else "—" for v in published_val)
           if any(pd.notna(v) for v in published_val) else "—")
    return [(val, test[0]), *zip(validation_cells(row, methods), test[1:], strict=True)]


def attach_singles(tables, files=PROCESSED_RESULTS):
    folder = files / "selections"
    sources = pd.concat([pd.read_csv(folder / name) for name in ("article_singles.csv", "offline_single.csv")])
    if not sources.validation_aggregation.eq("pooled_cycles").all():
        raise ValueError("Recompute single-model validation over all held-out cycles")
    sources = sources.rename(columns={"model": "single_model", "filter": "single_filter", "rmse_pp": "single_rmse", "mape_pct": "single_mape",
                                     "validation_rmse_pp": "single_val_rmse", "validation_mape_pct": "single_val_mape"})
    key = ["protocol", "group"]
    extra = pd.read_csv(folder / "protocol_validation.csv")
    peng = pd.read_csv(folder / "peng_author_validation.csv").assign(protocol="Peng · online")
    if len(peng) != 11 or not np.isfinite(peng[["author_val_rmse", "author_val_mape"]]).all().all():
        raise ValueError("Missing validation of Peng's model on held-out development cells")
    extra = pd.concat([extra, peng]).set_index(key, verify_integrity=True)
    sources = sources.set_index(key, verify_integrity=True)
    if not extra.index.isin(sources.index).all():
        raise ValueError("Unexpected validation groups")
    for col in ["our_val_rmse", "our_val_mape", "author_val_rmse", "author_val_mape", "validation_rows"]:
        prior = sources[col]
        supplied = extra[col].reindex(sources.index)
        overlap = prior.notna() & supplied.notna()
        np.testing.assert_allclose(prior[overlap], supplied[overlap], atol=1e-6, rtol=0)
        sources[col] = np.where(prior.notna(), prior, supplied)
    sources = sources.reset_index()
    for name, table in tables.items():
        single = sources.loc[sources.protocol.eq(name), ["group", "single_model", "single_rmse", "single_mape",
            "single_val_rmse", "single_val_mape", "author_val_rmse", "author_val_mape", "our_val_rmse", "our_val_mape", "validation_rows", "single_filter"]]
        if set(single.group) != set(table.group) or single.iloc[:, :6].isna().any().any():
            raise ValueError(f"{name}: missing paired single-model results")
        tables[name] = table.merge(single, on="group", validate="one_to_one")


def score_table(first_column, rows, *, recipes=None):
    show_paper_val = any(paper[0] != "—" for _, (paper, _, _) in rows)
    headings = [first_column]
    if show_paper_val:
        headings.append("Статья (валидация)")
    headings.extend(["Статья (тест)", "Ансамбль (валидация)", "Ансамбль (тест)",
                     "Одиночная модель (валидация)", "Одиночная модель (тест)"])
    alignment = "|---|" + "---:|" * (len(headings) - 1)
    if recipes is not None:
        if len(recipes) != len(rows):
            raise ValueError("Expected one ensemble description per row")
        headings.append("Состав ансамбля и веса")
        alignment += "---|"
    lines = ["| " + " | ".join(headings) + " |", alignment]
    for i, (label, (paper, ensemble, single)) in enumerate(rows):
        values = [label, *(paper if show_paper_val else paper[1:]), *ensemble, *single]
        if recipes is not None:
            values.append(recipes[i])
        lines.append("| " + " | ".join(value.replace("|", r"\|") for value in values) + " |")
    return lines


def folded(title, content):
    return ["<details>", f"<summary>{title}</summary>", "", *content, "", "</details>"]


def dataset_table(data, blends, *, yohannes=False, ensemble="our", collapsible=False):
    """Show ensemble weights in a separate column for collapsible tables."""
    rows = []
    recipes = []
    for _, row in data.iterrows():
        group = row["group"]
        label = YOHANNES_DATASETS[group] if yohannes else group
        paper, blend, single = article_cells(row, ensemble, "single")
        if pd.notna(row.paper_model):
            paper = (paper[0], f"{paper[1]}<br>{row.paper_model}")
        recipe = blends[group].replace("% + ", "%<br>")
        if collapsible:
            recipes.append(recipe)
        else:
            blend = (blend[0], f"{blend[1]}<br>{recipe}")
        single_test = f"{single[1]}<br>`{row.single_model}`"
        if pd.notna(row.single_filter) and row.single_filter != "none":
            single_test += f"<br>Фильтр `{row.single_filter}`"
        single = (single[0], single_test)
        rows.append((f"**{label}**", (paper, blend, single)))
    means = publication.summary(data, overall_scores(data))
    rows.append(("**Итого**", article_cells(means, ensemble, "single")))
    source = publication.sources(data)
    if collapsible:
        table = score_table("Группа", rows, recipes=[*recipes, "—"])
        return folded(f"Метрики и составы ансамблей по группам ({len(data)})", [source, "", *table])
    return [source, "", *score_table("Группа", rows)]


def peng_recipe(weights, processing):
    recipe = blend_text(weights)
    if processing.get("holt_span", 1) > 1:
        recipe += f"<br>Холт ({processing['holt_span']})"
    if lag := processing.get("lag_correction"):
        direction = ", только при снижении" if lag["downward_only"] else ""
        recipe += f"<br>EMA с поправкой на запаздывание ({lag['span']}{direction})"
    if processing.get("damage_filter"):
        recipe += "<br>Фильтр износа и восстановления"
    return recipe


def selected_peng(reference, files=PROCESSED_RESULTS):
    """Load the selected forecasts, pooled validation, model weights and causal filters."""
    folder = files / "peng_cnn_blend"
    data = pd.read_csv(folder / "by_group.csv").set_index("group", verify_integrity=True)
    plans = json.loads((folder / "plans.json").read_bytes())
    if set(reference.group) != set(data.index) or set(data.index) != set(plans) or len(data) != 11:
        raise ValueError("Incomplete Peng CNN comparison")
    data = data.loc[reference.group]
    metrics = ["peng_rmse_pp", "peng_mape_pct", "current_rmse_pp", "current_mape_pct"]
    np.testing.assert_allclose(data[metrics], reference[["author_rmse", "author_mape", "our_rmse", "our_mape"]],
                               atol=2e-6, rtol=0)
    if not np.isfinite(data[["selected_rmse_pp", "selected_mape_pct"]]).all().all():
        raise ValueError("Missing selected Peng CNN metrics")
    current = reference.set_index("group", verify_integrity=True).drop(
        columns=["weights", "postprocessing", "paper_rmse"], errors="ignore")
    val = pd.read_csv(folder / "by_group_validation.csv").set_index("group", verify_integrity=True)
    if set(val.index) != set(data.index) or not val.validation_rows.gt(0).all():
        raise ValueError("Incomplete pooled Peng validation")
    val = val.loc[data.index]
    np.testing.assert_array_equal(val.validation_rows, current.validation_rows)
    np.testing.assert_allclose(val[["current_val_rmse", "current_val_mape"]],
                               current[["our_val_rmse", "our_val_mape"]], rtol=0, atol=1e-8)
    if not np.isfinite(val[["selected_val_rmse", "selected_val_mape"]]).all().all():
        raise ValueError("Missing selected Peng validation metrics")
    current["our_rmse"], current["our_mape"] = data.selected_rmse_pp, data.selected_mape_pct
    current["our_val_rmse"], current["our_val_mape"] = val.selected_val_rmse, val.selected_val_mape
    recipes = {}
    for group in data.index:
        plan = plans[group]["selected"]
        weights = plan["weights"]
        count = component_count(weights)
        if count != plan["model_count"] or not 1 <= count <= MAX_ENSEMBLE_MODELS:
            raise ValueError(f"Incorrect number of model heads for {group}")
        recipes[group] = peng_recipe(weights, plan["postprocessing"])
    return current.reset_index(), recipes


def peng_online_methods(released, files):
    """Update the ensemble chosen on validation cells, keeping the single-model baseline."""
    folder = files / "peng_online_selection"
    if not folder.exists():
        return released
    table, previous = released
    groups = table.set_index("group", verify_integrity=True).copy()
    scores = pd.read_csv(folder / "comparison.csv").set_index("group", verify_integrity=True)
    plans = json.loads((folder / "plans.json").read_bytes())
    if set(groups.index) != set(scores.index) or set(groups.index) != set(plans):
        raise ValueError("Incomplete Peng online method comparison")
    scores = scores.loc[groups.index]
    metrics = ["our_val_rmse", "our_val_mape", "our_rmse", "our_mape"]
    def columns(role):
        return [f"{split}_{role}_{key}" for split in ("val", "test") for key in ("rmse_pp", "mape_pct")]
    np.testing.assert_allclose(groups[metrics], scores[columns("current")], atol=2e-6, rtol=0)
    if not np.isfinite(scores[columns("selected")]).all().all():
        raise ValueError("Missing selected Peng scores")
    groups[metrics] = scores[columns("selected")].to_numpy()
    recipes = dict(previous)
    for group, entry in plans.items():
        method, cfg = entry["method"], entry["config"]
        if scores.at[group, "method"] != method:
            raise ValueError(f"{group}: method differs from the frozen validation plan")
        if method == "current":
            continue
        if method == "peng_conditional_blend":
            regions = {"all": "все циклы", "below": "низкий SoH", "above": "высокий SoH"}
            who = "медиана компонент" if cfg["expert"] == "median" else cfg["expert"]
            detail = f"{who}, доля до {cfg['share']:.0%} ({regions[cfg['region']]})"
        elif method == "peng_innovation_filter":
            when = "с учётом разногласия моделей" if cfg["gate"] == "disagreement" else "на каждом цикле"
            detail = f"локальный тренд, блок {cfg['block']}, доля {cfg['strength']:.0%} {when}"
        else:
            # These plans already include all normalised weights.
            weights = cfg["weights"]
            if not 1 <= component_count(weights) <= MAX_ENSEMBLE_MODELS:
                raise ValueError(f"{group}: invalid ensemble size")
            recipes[group] = peng_recipe(weights, cfg.get("postprocessing", {}))
            detail = "доли зафиксированы по валидации"
        recipes[group] += "<br>" + detail
    return groups.reset_index(), recipes


def selected_zhao(released, files):
    """Apply the validation-locked residual blend to the archived Zhao comparison."""
    folder = files / "pgkan_age_residual"
    if not folder.exists():
        return released
    groups, base_recipes = released
    current = groups.set_index("group", verify_integrity=True).copy()
    recipes = dict(base_recipes)
    scores = pd.read_csv(folder / "comparison.csv").set_index("group", verify_integrity=True)
    valid = pd.read_csv(folder / "validation.csv").set_index(["group", "share"], verify_integrity=True)
    plans = json.loads((folder / "plans.json").read_bytes())
    cohort = pd.read_csv(files / "author_refit/pgkan_online.csv").set_index("group", verify_integrity=True)
    keys = set(current.index)
    if any(set(source) != keys for source in (plans, scores.index, valid.index.get_level_values("group"), cohort.index)):
        raise ValueError("Zhao result groups do not match the reference protocol")
    metrics = ["our_val_rmse", "our_val_mape", "our_rmse", "our_mape"]
    score_columns = {method: [f"{split}_{method}_{metric}" for split in ("val", "test")
                             for metric in ("rmse_pp", "mape_pct")] for method in ("selected", "current")}
    families = {"KAN": "kan", "PI-KAN": "kan_pi", "LSTM": "lstm", "GRU": "gru", "Transformer": "transformer"}
    for group, plan in plans.items():
        row = scores.loc[group]
        share, weights = plan["share"], plan["weights"]
        if row.share != share or weights.get("age_spline_boost", 0.) != share:
            raise ValueError(f"{group}: test results use a different share from the validation plan")
        selected = row[score_columns["selected"]].to_numpy(dtype=float)
        if not np.isfinite(selected).all() or (selected < 0).any():
            raise ValueError(f"{group}: invalid selected RMSE or MAPE")
        baseline = current.loc[group, metrics].to_numpy(dtype=float)
        np.testing.assert_allclose(row[score_columns["current"]].to_numpy(dtype=float), baseline, rtol=0, atol=1e-6)
        check = valid.loc[group, share]
        if check.rows != current.at[group, "validation_rows"] or (row.test_rows, row.test_cells) != (
                cohort.at[group, "matched_cycles"], cohort.at[group, "test_cells"]):
            raise ValueError(f"{group}: the validation or test cohort changed")
        np.testing.assert_allclose(selected[:2], [check.rmse_pp, check.mape_pct], rtol=0, atol=1e-8)
        if share == 0:
            np.testing.assert_allclose(selected, baseline, rtol=0, atol=1e-6)
            continue
        # The two fitted stages form one additive predictor with one outer weight.
        if len(weights) + 1 > MAX_ENSEMBLE_MODELS:
            raise ValueError(f"{group}: residual blend exceeds the fitted-model budget")
        names = {families.get(n.partition(" (ширина ")[0], n): n for n in json.loads(current.at[group, "weights"])}
        names["age_spline_boost"] = "сплайновый Ridge + HistGB по остаткам"
        displayed = {names[n]: w for n, w in weights.items()}
        recipes[group] = blend_text(displayed)
        current.loc[group, metrics] = selected
        current.at[group, "weights"] = json.dumps(displayed, ensure_ascii=False)
    return current.reset_index(), recipes


def released_protocols(files):
    tables = article_tables(files)
    blends = article_blends(tables, files)
    attach_singles(tables, files)
    publication.attach(tables, files / "selections/published_article_metrics.csv")
    wang = "Wang PINN · offline"
    tables[wang] = publication.wang_test_scores(tables[wang], files / "selections/wang_paper_scoring.csv")
    return {name: (groups, blends[name]) for name, groups in tables.items()}


def report_protocols(files=PROCESSED_RESULTS, *, released=None):
    """Return the nine current protocol tables and recipes in publication order."""
    if released is None:
        released = released_protocols(files)
    current = {name: released[name] for comparisons in REPORT_SECTIONS.values() for name, _ in comparisons}
    name = "Peng · online"
    current[name] = peng_online_methods(selected_peng(current[name][0], files), files)
    name = "Zhao PGKAN · online"
    current[name] = selected_zhao(current[name], files)
    return current


def papers_overview():
    current = report_protocols()
    peng = peng_cohort()
    audit = pd.read_csv(PROCESSED_RESULTS / "full_suite/online_authors.csv")
    paired = audit[audit.author.isin(["liu", "wang"])]
    if not paired[["scored", "same_development_cells", "same_test_cells"]].all().all() or paired.target_mismatches.any():
        raise ValueError("Recheck the README description of matched Liu and Wang splits")
    shared = paired.pivot(index="online_unit", columns="author", values="shared_rows")
    if set(shared.index) != set(peng.index) or not shared.liu.equals(shared.wang):
        raise ValueError("Liu and Wang comparison groups or matched row counts differ")
    example = paired.set_index(["author", "group"]).loc["liu", "XJTU_B1"]
    peng_cycles = f"{peng.cycles.sum():,}".replace(",", " ")
    matched_cycles = f"{shared.liu.sum():,}".replace(",", " ")

    lines = []
    for mode, comparisons in REPORT_SECTIONS.items():
        lines.extend([f"### {mode}", ""])
        if mode == "Online":
            lines.append("К моменту прогноза модель видит только уже записанные измерения. Параметры нормировки считаем по обучающим ячейкам.")
        else:
            lines.append("Модель может использовать всю историю ячейки, включая циклы после момента оценки. Так можно разобрать запись уже завершённого испытания.")
        rows = []
        recipe_links = []
        validation_counts = {}
        wins_by_study = []
        for name, label in comparisons:
            groups, _ = current[name]
            total = publication.summary(groups, overall_scores(groups))
            wins = publication.wins(groups, "our")
            validation_counts.setdefault(int(groups.validation_rows.sum()), []).append(label)
            rows.append((f"**{label}**", article_cells(total, "our", "single")))
            recipe_links.append(f"[По группам ({len(groups)})](#{GROUP_ANCHORS[name]})")
            if wins != "—":
                study = label.split(" · ")[0]
                for result in wins.split("<br>"):
                    fraction, metric = result.split(" · ")
                    groups_won = fraction.replace("/", " из ")
                    score = "обе ошибки" if metric == "обе" else metric
                    wins_by_study.append(f"В {groups_won} групп {score} ниже, чем у {study}.")
        table = score_table("Протокол", rows, recipes=recipe_links)
        table.extend(["", "**Число циклов на валидации**", ""])
        for count, names in validation_counts.items():
            total_cycles = f"{count:,}".replace(",", " ")
            table.append(f"- {total_cycles} — {', '.join(names)}")
        lines.extend(["", *folded(f"Сводная таблица {mode.lower()}", table), ""])
        if wins_by_study:
            lines.extend([" ".join(wins_by_study), ""])
        if mode == "Online":
            lines.extend([f"В тестовой выборке Peng {peng_cycles} циклов. В каждой из 11 групп берём наименьшую RMSE среди восьми вариантов из статьи. Среднее этих минимумов используем для сравнения. [Таблица 10 Peng](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010)", ""])
        else:
            lines.extend(["У Wang ошибки усредняют по сегментам и делят абсолютную ошибку на прогноз при расчёте MAPE. Группу MIT исключили из подсчёта из-за расхождения таблицы 2 с приложением S6. Часть моделей ReCharge подбирали с учётом тестовых ошибок. У Yohannes сравниваем со средним по десяти запускам из таблицы S4. [Условия отбора](#условия-сравнения) · [Таблица 2 Wang](https://www.nature.com/articles/s41467-024-48779-z/tables/2) · [Приложение Yohannes](https://ars.els-cdn.com/content/image/1-s2.0-S2666546826002545-mmc1.docx)", ""])

    lines.extend(["## Как авторы выбирали модели", "",
                  "Валидационные ошибки рассчитала команда ReCharge. "
                  "Для Peng в столбце «Статья (тест)» указана конфигурация с наименьшей опубликованной RMSE в каждой группе.", ""])
    selection_rows = ["| Статья и датасеты | Как выбирали модель или эпоху | Что означает результат на тесте |",
                      "|---|---|---|"]
    for author, note in SELECTION.items():
        sources = " · ".join(f"[{title}]({url})" for title, url in note.sources.items())
        selection_rows.append(f"| **{author} · {note.model}**<br>{note.datasets} | {note.selection} | {note.comparison} {sources} |")
    lines.extend([*folded("Правила отбора по пяти статьям и всем датасетам", selection_rows), ""])
    lines.extend(["## Метрики и ансамбли по датасетам", "", f'<a id="{GROUP_ANCHORS["Peng · online"]}"></a>', "",
                  "### Bo Peng · Deployable Self-Referenced Features · online", "",
                  "Для каждой группы мы сравнили от 39 до 42 одиночных моделей. Выбирали модель по минимальной RMSE на всех валидационных циклах группы. При равной RMSE брали вариант с меньшей MAPE. [Проверенные кандидаты](processed_results/selections/article_singles.csv) · [Как авторы выбирали модели](#как-авторы-выбирали-модели)", ""])
    groups, recipes = current["Peng · online"]
    lines.extend(dataset_table(groups, recipes, collapsible=True))
    lines.extend(["", "В ансамбль включали до пяти моделей. Веса подбирали на трёх разбиениях по ячейкам. Затем проверяли, помогают ли условные веса и фильтр по истории циклов. [Сравнение восьми вариантов](processed_results/peng_online_selection/README.md) · [Базовые веса](processed_results/peng_cnn_blend/plans.json) · [Выбор по валидации](processed_results/peng_online_selection/README.md#как-выбирали-модели) · [Итоговые параметры](processed_results/peng_online_selection/plans.json)", "",
                  "### Когда можно оценить SoH в режиме online", "",
                  "У Peng, Liu, Wang и Zhao для оценки текущего цикла нужны признаки его зарядки. В опытах Yohannes до заряда используем семь признаков последней завершённой зарядки и историю до неё. После заряда доступны признаки текущей зарядки. Этот режим также охватывает первую запись батареи. [Признаки и разбиения Yohannes](processed_results/yohannes_chemistries/README.md#когда-можно-дать-прогноз)", "",
                  "### Другие исследования", "",
                  f"В опытах Liu и Wang по протоколу online мы оставили одни и те же {matched_cycles} тестовых циклов. [Условия сравнения](BENCHMARKS.md#что-совпадает-с-протоколами-статей) · [Источники опубликованных чисел](processed_results/selections/published_article_metrics.csv)"])
    for mode, comparisons in REPORT_SECTIONS.items():
        for name, label in comparisons:
            if name == "Peng · online":
                continue
            lines.extend(["", f'<a id="{GROUP_ANCHORS[name]}"></a>', "", f"#### {mode} · {label}", ""])
            groups, recipes = current[name]
            if name == "Zhao PGKAN · online" and (PROCESSED_RESULTS / "pgkan_age_residual").is_dir():
                lines.extend(["В XJTU и TJU вес прогноза Ridge с поправкой HistGB составил 20%, в MIT и HUST — 0%. "
                              "Ridge оценивает возрастной тренд, а HistGB предсказывает поправку по признакам зарядки. Вес их общего прогноза подбирали на валидации. "
                              "[Сравнение с предыдущим ансамблем и отдельным кандидатом](processed_results/pgkan_age_residual/README.md)", ""])
            lines.extend(dataset_table(groups, recipes, yohannes=name.startswith("Yohannes"), collapsible=True))
    overview = "\n".join(lines).strip()
    lines = []
    lines += ["", "### Что совпадает с протоколами статей", "",
              "| Сравнение | Что совпадает | Что учитывать при чтении метрик |",
              "|---|---|---|",
              f"| Peng, таблица 10 (online) | {len(peng)} групп, {peng.test_cells.sum()} тестовые батареи и {peng_cycles} циклов. В Pipeline B границы нормировки берутся с обучающих батарей, индекс сохранённой записи делится на 200. | Ошибку сначала считают по каждой батарее, затем усредняют по группе и берут медиану пяти запусков. Статья публикует RMSE. Локальный повтор позволяет проверить также MAPE на тех же батареях. [Таблица 10](https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010) · [Локальный повтор](processed_results/full_suite/peng_article_refit.csv) |",
              f"| Liu PIKAN и Wang PINN4SOH, online | У каждого автора совпали списки батарей разработки и теста во всех {len(shared)} группах. Ошибки обеих сторон пересчитаны на {matched_cycles} общих циклах с проверкой меток SoH. | Авторские сети переобучены с seed 42 и исходной обработкой полной записи. ReCharge использует доступную к моменту оценки историю. Разница в ошибке отражает и выбор модели, и доступ к данным. [Сверка батарей, циклов и меток](processed_results/full_suite/online_authors.csv) |",
              "| Опубликованный чекпойнт Liu, online | Прогнозы отдельно сопоставлены с сохранённым чекпойнтом Liu по ключу «батарея, цикл» и значению SoH. | Чекпойнт используется для дополнительной локальной сверки. Колонка «Статья» берёт числа только из опубликованного источника, указанного при этом протоколе. [Сверка с чекпойнтом](processed_results/full_suite/matched_liu_checkpoint.csv) · [Источники таблиц](processed_results/selections/published_article_metrics.csv) |",
              "| Zhao PGKAN | ReCharge и локальный повтор PGKAN проверены на четырёх разбиениях открытого кода. Батчи XJTU и TJU объединены внутри каждого набора. | Для TJU код даёт 104 батареи разработки и 26 тестовых, приложение статьи — 105 и 25. В третьем батче код откладывает две батареи, приложение указывает одну. [Приложение, таблица I](https://ars.els-cdn.com/content/image/1-s2.0-S2352152X26044324-mmc1.pdf) · [Батареи и циклы повтора](processed_results/author_refit/pgkan_online.csv) |",
              "| Yohannes IAW-PI-EKAN | В итоговом offline-сравнении тестовые метки совпали с архивом на восьми наборах. | В публикации усредняются ошибки десяти сетей. Ошибку усреднённого прогноза и результат онлайн-обработки до или после заряда проверили отдельно. [Сверка с архивом](processed_results/yohannes_chemistries/matched_offline.csv) · [Online-повтор](processed_results/online_neural_blends/comparisons.csv) |",
              "", f"**Пример XJTU-2C (XJTU B1).** На тех же двух тестовых ячейках Peng оценивает {example.online_rows} циклов. После сопоставления с Liu остаётся {example.shared_rows} общих циклов. У выбранных для каждого протокола моделей ReCharge RMSE составляет {number(current['Peng · online'][0].set_index('group').at['XJTU-2C', 'our_rmse'])} п.п. на первом наборе строк и {number(current['Liu PIKAN · online'][0].set_index('group').at['XJTU_B1', 'our_rmse'])} п.п. на втором. Внутри каждой пары обе стороны оценены на одних строках. [Результаты Peng](README.md#peng-online) · [Результаты Liu](processed_results/online_neural_blends/comparisons.csv)",
              "", "У Wang ошибки в статье приведены в таблице 2. Для отдельной проверки также подсчитано среднее ошибок десяти архивных запусков. [Таблица 2 Wang](https://www.nature.com/articles/s41467-024-48779-z/tables/2) · [Проверка по чекпойнтам](processed_results/author_refit/wang_archive.csv)"]
    lines += ["", "В таблицах указаны RMSE в п.п. SoH, MAPE в процентах и веса ансамбля для каждой группы. Прочерк означает, что для этой выборки нет подтверждённого значения. При подсчёте групп с меньшей ошибкой учитываются только сопоставимые результаты.",
              "", "В offline-протоколе Wang запись делят на сегменты по скачкам SoH. В знаменателе MAPE используют прогноз. Для MIT таблица 2 расходится с приложением S6 и архивом авторов, поэтому результат приведён для справки. В протоколе Yohannes до начала зарядки доступны циклы по t−1 включительно, после зарядки — и текущий цикл t. [Конфигурации и метрики валидации](processed_results/online_neural_blends/capacity_curves.csv) · [Сверка с таблицей Wang](processed_results/selections/wang_paper_scoring.csv)"]
    lines += ["", "[Как авторы выбирали модели и эпохи для каждого датасета](README.md#как-авторы-выбирали-модели)"]
    return overview, "\n".join(lines).strip()


def battery_applications():
    catalog = json.loads((PROJECT_ROOT / "results_analysis_code/battery_applications.json").read_bytes())
    lines = [catalog["lead"]]
    for section in catalog["sections"]:
        lines += ["", "<details>", f"<summary>{section['title']}</summary>", "",
                  "| Датасет | Ячейка | Где используется | Применимость к кикшерингу | Источники |",
                  "|---|---|---|---|---|"]
        for dataset, cell, use, relevance, ids in section["rows"]:
            sources = [catalog["sources"][key] for key in ids]
            links = " · ".join(f"[{s['label']}]({s['url']})" for s in sources)
            lines.append(f"| {dataset} | {cell} | {use} | {relevance} | {links} |")
        if section.get("note"):
            lines += ["", section["note"]]
        lines += ["", "</details>"]
    lines += ["", catalog["takeaway"]]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    update_block(PROJECT_ROOT / "README.md", "battery-applications", battery_applications(), args.check)
    update_xjtu_readmes(PROJECT_ROOT, check=args.check)
    overview, groups = papers_overview()
    update_block(PROJECT_ROOT / "README.md", "article-comparison", overview, args.check)
    update_block(PROJECT_ROOT / "BENCHMARKS.md", "article-groups", groups, args.check)


if __name__ == "__main__":
    main()
