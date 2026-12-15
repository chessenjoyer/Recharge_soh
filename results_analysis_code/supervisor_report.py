"""Build the supervisor's Word report from the same released scores as the README."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from results_analysis_code import published_table as publication
from results_analysis_code.nir_criteria import research_defense
from results_analysis_code.paper_selection import SELECTION
from results_analysis_code.word_tables import number, page, source_link, table
from results_analysis_code.xjtu_diagnostics_report import partial_charge, regime_transfer, wang_losses
from results_analysis_code.xjtu_report import heldout_appendix
from soh.constants import PROJECT_ROOT
from soh.yohannes.chemistry_data import FOLDERS

PAPERS = {
    "Peng": ("Bo Peng (2026). Deployable Self-Referenced Features for Cross-Cell Battery State-of-Health Estimation: Randomized Pairing Controls and Benchmarking.", "10.3390/en19204805"),
    "Liu": ("Lei Liu и соавт. (2026). Physics-informed and interpretable state of health estimation framework for lithium-ion batteries.", "10.1016/j.est.2026.120860"),
    "Wang": ("Fujin Wang и соавт. (2024). Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis.", "10.1038/s41467-024-48779-z"),
    "Zhao": ("Hongwei Zhao и соавт. (2026). Interpretable physics-guided neural networks for state of health estimation of lithium-ion battery.", "10.1016/j.est.2026.124768"),
    "Yohannes": ("Zekariyas Yohannes и соавт. (2026). Cross-chemistry battery state-of-health estimation from adaptive partial charging using interpretable physics-informed Efficient Kolmogorov–Arnold networks.", "10.1016/j.egyai.2026.100928"),
}

REPO = "https://github.com/chessenjoyer/Recharge_soh"
MODEL_COLUMNS = ["Ансамбль\nвалидация", "Ансамбль\nтест", "Одиночная\nвалидация", "Одиночная\nтест"]


def pair(row, prefix):
    return f"{number(row[prefix + '_rmse'])} / {number(row[prefix + '_mape'])}"


def clean_recipe(value):
    return value.replace("`", "").replace("<br>", "\n")


def new_document():
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.left_margin = section.right_margin = Inches(.72)
    section.top_margin, section.bottom_margin = Inches(.7), Inches(.72)
    section.footer_distance = Inches(.29)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11)
    normal.paragraph_format.space_after = Pt(5.5)
    normal.paragraph_format.line_spacing = 1.07
    for name, size, colour in (("Title", 27, "151B20"), ("Heading 1", 19, "153845"), ("Heading 2", 14, "194E5C")):
        style = doc.styles[name]
        style.font.name, style.font.size, style.font.color.rgb = "Calibri", Pt(size), RGBColor.from_string(colour)
        style.paragraph_format.space_after = Pt(6)
        for border in style.element.xpath("w:pPr/w:pBdr"):
            border.getparent().remove(border)
    foot = section.footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    foot.add_run("ReCharge   ·   Исследование SoH     /     ")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    foot._p.append(field)
    doc.core_properties.author = "ReCharge"
    doc.core_properties.title = "Оценка состояния батарей по началу зарядки"
    return doc


def battery_applications(doc):
    catalog = json.loads(Path(__file__).with_name("battery_applications.json").read_text(encoding="utf-8"))
    sources = catalog["sources"]
    for i, section in enumerate(catalog["sections"]):
        page(doc, section["title"])
        if i == 0:
            doc.add_paragraph(catalog["lead"])
        rows = []
        cited = set()
        for dataset, cell, use, relevance, keys in section["rows"]:
            refs = ", ".join(keys)
            rows.append([f"{dataset}\n[{refs}]", cell, use, relevance])
            cited.update(keys)
        table(doc, ["Набор", "Ячейка", "Применение", "Связь с кикшерингом"],
              rows, [0.91, 1.80, 1.89, 2.20], size=10, padding=3)
        p = doc.add_paragraph(style="Caption")
        p.add_run("Источники").bold = True
        for index, key in enumerate(sorted(cited, key=int)):
            if index % 2 == 0:
                p.add_run().add_break()
            else:
                p.add_run("   · ")
            source_link(p, sources[key]["url"], f'[{key}] {sources[key]["label"]}')
        if section.get("note"):
            doc.add_paragraph(section["note"])
        if i == len(catalog["sections"]) - 1:
            doc.add_paragraph(catalog["takeaway"])


def introduction(doc, peng, overall, files, figure):
    page(doc, "Сравнение с опубликованными методами")
    gain = 100 * (1 - overall.our_rmse / overall.paper_rmse_pp)
    wins = publication.wins(peng, "our").split(" · ")[0]
    counts = pd.read_csv(files / "architecture_search/peng_tuned_comparison.csv")
    doc.add_paragraph(f"На {counts.test_cells.sum()} тестовых ячейках в протоколе Bo Peng средняя по 11 группам "
                      f"RMSE ансамбля составила {number(overall.our_rmse)} п.п. SoH. Среднее минимумов из таблицы 10 "
                      f"составило {number(overall.paper_rmse_pp)} п.п. Снижение ошибки — {number(gain, 1)}%. "
                      f"Ансамбль точнее в {wins.replace('/', ' из ')} групп. Тестовая MAPE ReCharge — {number(overall.our_mape)}%.")
    experiment = files / "peng_online_selection/comparison.csv"
    if experiment.is_file():
        comparison = pd.read_csv(experiment)
        old = comparison[["test_current_rmse_pp", "test_current_mape_pct"]].mean()
        doc.add_paragraph(f"На тех же батареях предыдущий ансамбль ReCharge давал {number(old.iloc[0])} / "
                          f"{number(old.iloc[1])} (RMSE / MAPE). Состав моделей и способ обработки прогноза "
                          f"выбирали отдельно для каждой группы по валидации.")
    doc.add_heading("Какой прогноз проверяли", level=2)
    doc.add_paragraph("Модель оценивает SoH отдельной литий-ионной ячейки в текущем цикле по данным зарядки. "
                      "Например, разрядная ёмкость 1,80 А·ч при номинале 2,00 А·ч даёт эталонный SoH 90%. "
                      "В XJTU источником эталона служит опубликованная ёмкость Wang. Её соответствие исходному "
                      "разряду зависит от режима. В Stanford эталон строят по диагностическим измерениям.")
    doc.add_paragraph("В режиме online модель получает измерения, доступные к моменту оценки SoH. В режиме offline "
                      "ей доступна вся записанная история тестовой ячейки. В эксплуатации оценку нужно выдавать во время "
                      "работы батареи, поэтому для этой задачи рассматриваем результаты online.")
    doc.add_picture(str(figure), width=Inches(6.6))
    doc.add_paragraph("Рисунок 1. Положительное значение означает меньшую RMSE у ReCharge. "
                      "Каждая полоса сравнивает модели внутри одного режима испытаний.", style="Caption")

    errors = peng.set_index("group")
    delta = (errors.our_rmse - errors.paper_rmse_pp).sort_values(ascending=False)
    doc.add_heading("Различия по режимам испытаний", level=2)
    doc.add_paragraph("У ReCharge ошибка RMSE выше, чем у опубликованной модели, в следующих группах: " + ", ".join(f"{key} (+{number(value)} п.п.)" for key, value in delta[delta > 0].items())
                      + f". Наибольшее снижение ошибки — на {delta.index[-1]} ({number(-delta.iloc[-1])} п.п.).")
    source_link(doc.add_paragraph("Модели и ошибки по группам приведены в таблице 10 статьи Bo Peng."), "https://www.mdpi.com/1996-1073/19/20/4805#energies-19-04805-t010")
    doc.add_paragraph("На XJTU физические ограничения снизили ошибку отдельной "
                      "сети Wang. При переносе на новый режим средняя ошибка CatBoost выросла. "
                      "Оценку можно получить и в начале зарядки, с большей ошибкой, чем по полной стадии.")


def methods(doc, sections, summaries, files):
    page(doc, "Протоколы и условия сравнения")
    doc.add_paragraph("В статье и у ReCharge могут совпадать названия наборов и различаться метки, тестовые циклы, "
                      "момент прогноза и способ усреднения. Итоги ниже относятся к указанным разбиениям. "
                      "«Спр.» отмечает опубликованную цифру из другого протокола или с другим охватом. "
                      "В строке сводки объединены группы с разными моделями и весами. Номер приложения отсылает к выбранным составам.")
    rows = []
    for mode, entries in sections.items():
        for key, label in entries:
            row = summaries[key]
            paper, ensemble, single = publication.tests(row, ["our", "single"])
            rows.append([f"{label}\n{mode.lower()} · прил. {len(rows) + 1}", paper.replace(" (справочно)", "\nспр."), pair(row, "our_val"), ensemble,
                         pair(row, "single_val"), single])
    table(doc, ["Протокол", "Статья\nтест", *MODEL_COLUMNS],
          rows, [1.46, 1.09, 1.06, 1.06, 1.06, 1.06], size=9)
    doc.add_heading("Как читать результаты", level=2)
    doc.add_paragraph("Liu и Wang online проверены на 66 751 общих тестовых циклах. Одинаковые показатели ReCharge "
                      "соответствуют одним и тем же предсказаниям. В offline-сравнении Wang авторский код усредняет "
                      "ошибки по сегментам и делит ошибку MAPE на предсказанный SoH. На MIT таблица 2 и приложение S6 "
                      "расходятся. В остальных 10 из 10 групп обе ошибки ReCharge ниже опубликованных при ретроспективном выборе моделей.")
    doc.add_paragraph("У Yohannes в таблице S4 усреднены ошибки десяти отдельных запусков. В offline ReCharge выигрывает "
                      "по обеим метрикам в пяти из восьми наборов, но средняя ошибка статьи ниже. "
                      "В online после зарядки лучшая по валидации одиночная модель в среднем точнее ансамбля на тесте.")
    doc.add_paragraph("Для Liu и Zhao в сводке стоит прочерк, когда в реестре источников отсутствует точная опубликованная "
                      "пара с нужным охватом. По этим строкам вывод о превосходстве над статьёй сделать нельзя.")
    experiment = files / "pgkan_age_residual/comparison.csv"
    if experiment.exists():
        results = pd.read_csv(experiment)
        old = results[["test_current_rmse_pp", "test_current_mape_pct"]].mean()
        new = results[["test_selected_rmse_pp", "test_selected_mape_pct"]].mean()
        doc.add_paragraph("На разбиениях Zhao валидация выбрала для XJTU и TJU долю 20% у модели «сплайн возраста + "
                          "бустинг по остаткам». По четырём группам тестовые RMSE / MAPE снизились с "
                          f"{number(old.iloc[0])} / {number(old.iloc[1])} до {number(new.iloc[0])} / {number(new.iloc[1])}. "
                          "Контроль — предыдущий ансамбль ReCharge на тех же батареях.")


def pooled_xjtu(doc, reference):
    pooled = reference / "experiments/xjtu_pooled_physics/results"
    scores = pd.read_csv(pooled / "comparison.csv").set_index("group", verify_integrity=True)
    separate = pd.read_csv(reference / "processed_results/peng_online_selection/comparison.csv")
    released = separate.set_index("group", verify_integrity=True).loc[scores.index]
    shared = pd.read_csv(pooled / "model_scores.csv").query("model == 'shared'").set_index("group", verify_integrity=True).loc[scores.index]

    def metrics(frame, prefix):
        return frame[[prefix + "_rmse_pp", prefix + "_mape_pct"]].to_numpy()

    def metric_pair(values):
        return " / ".join(number(value) for value in values)

    page(doc, "Совместное обучение ансамблей на XJTU")
    doc.add_paragraph("Сравнили три схемы на одних и тех же 13 тестовых ячейках и 5 587 циклах шести режимов XJTU. "
                      "Раздельная схема обучает модели только на батареях своего режима. В двух общих схемах "
                      "базовые модели обучены на батареях всех режимов. Состав и веса ансамблей выбирали "
                      "по валидационным батареям. Веса единого ансамбля зафиксировали сразу для всех шести режимов.")
    base = metrics(scores, "release")
    common = metrics(scores, "shared")
    np.testing.assert_allclose(base, metrics(released, "test_selected"), rtol=0, atol=2e-6,
                               err_msg="The published XJTU baseline differs from the separate Peng ensemble")
    np.testing.assert_allclose(common, metrics(shared, "test"), rtol=0, atol=2e-6,
                               err_msg="The published common ensemble differs from its group score table")
    schemes = [
        ("Раздельное, свои веса", metrics(released, "val_selected"), base),
        ("Общее, свои веса", metrics(scores, "val"), metrics(scores, "test")),
        ("Общее, единые веса", metrics(shared, "val"), common),
    ]
    doc.add_heading("Средние ошибки шести режимов", level=2)
    rows = []
    for label, valid, test in schemes:
        mean = test.mean(axis=0)
        gain = 100 * (1 - mean / base.mean(axis=0))
        delta = [number(value, 1) + "%" for value in gain] if test is not base else ["—", "—"]
        validation = metric_pair(valid.mean(axis=0))
        if test is base:
            validation = "**" + validation + "**"
        values = [metric_pair(mean), *delta]
        if test is common:
            values = ["**" + value + "**" for value in values]
        rows.append([label, validation, *values])
    table(doc, ["Обучение моделей и выбор весов", "Валидация\nRMSE / MAPE", "Тест\nRMSE / MAPE",
                "Снижение RMSE", "Снижение MAPE"], rows, [1.73, 1.48, 1.48, 1.02, 1.02], size=9.5)
    doc.add_paragraph("RMSE указана в процентных пунктах SoH, MAPE — в процентах. Каждый режим имеет равный вес. "
                      "Снижение на тесте рассчитано относительно раздельной схемы по значениям до округления. "
                      "Валидационные ошибки ансамблей рассчитаны на данных подбора весов.")
    doc.add_heading("Тестовые ошибки по режимам XJTU", level=2)
    rows = []
    for group, separate, pooled in zip(scores.index, base, common, strict=True):
        separate_text, pooled_text = metric_pair(separate), metric_pair(pooled)
        if (separate < pooled).all():
            separate_text = "**" + separate_text + "**"
        elif (pooled < separate).all():
            pooled_text = "**" + pooled_text + "**"
        rows.append([group.removeprefix("XJTU-"), separate_text, pooled_text])
    table(doc, ["Режим", "Раздельная схема\nRMSE / MAPE", "Единый ансамбль\nRMSE / MAPE"],
          rows, [1.71, 2.45, 2.57], size=9.5, padding=1)
    doc.add_heading("Исключение для режима R2.5", level=2)
    i = scores.index.get_loc("XJTU-R2.5")
    base_r25, shared_r25 = base[i], common[i]
    growth = 100 * (shared_r25 / base_r25 - 1)
    both_better = ((common < base).all(axis=1)).sum()
    doc.add_paragraph(f"Единый ансамбль снизил обе тестовые ошибки в {both_better} из {len(scores)} режимов. "
                      f"Тест XJTU-R2.5 включает 1 123 цикла двух ячеек (№ 4 и № 8). "
                      f"Раздельное обучение дало {metric_pair(base_r25)}, "
                      f"общее с едиными весами — {metric_pair(shared_r25)}. "
                      f"Переход к единому ансамблю повысил RMSE на {number(growth[0], 1)}% и MAPE на {number(growth[1], 1)}%.")
    doc.add_paragraph("Для охвата всех шести режимов на этой выборке предпочтителен один общий ансамбль. "
                      "В него вошли TabPFN (48%), MLP (18%), PINN4SOH (14%), CatBoost (13%) и RBF (7%). "
                      "Раздельная и общая схемы различаются составом моделей, поэтому снижение ошибок "
                      "характеризует переход между схемами в целом.")
    source_link(doc.add_paragraph("По каждому режиму доступны прогнозы и составы ансамблей."),
                REPO + "/blob/main/experiments/xjtu_pooled_physics/TABLES.md", "Результаты XJTU")


def design(doc, files):
    page(doc, "Методика и ограничения")
    doc.add_heading("Из зарядки в признаки", level=2)
    doc.add_paragraph("В опытах Peng для одного цикла доступны 16 агрегатов зарядки. Табличные модели получают "
                      "текущие признаки и, в вариантах history, характеристики предшествующих зарядок. "
                      "CNN–Transformer с пространственным и канальным вниманием CBAM и вариант без него получают до десяти "
                      "последовательных зарядок. Нормировку обучают на тренировочных ячейках каждого фолда. "
                      "В online отсутствуют нормировка по будущему сроку жизни тестовой ячейки и отсев тестовых циклов по ёмкости.")
    doc.add_paragraph("У Yohannes до заряда используются семь признаков последней завершённой зарядки и предшествующая "
                      "история. После заряда доступны семь признаков текущего цикла, включая длительность, наклон, "
                      "стандартное отклонение и другие характеристики напряжения. Первый цикл ячейки появляется только во втором варианте.")
    doc.add_heading("Как ReCharge выбирал ансамбль для сравнения с Peng", level=2)
    doc.add_paragraph("Прогноз ансамбля — взвешенная сумма прогнозов его компонент. Оптимизатор SLSQP ищет "
                      "неотрицательные веса с суммой 1 по валидационным прогнозам. Батареи получают равный вес при сравнении "
                      "кандидатов. Если активных компонент больше пяти, удаляем по одной и повторяем подбор. "
                      "Для новых смесей уточняем веса переносами по одному процентному пункту. Выбор учитывает обе "
                      "ошибки и разброс изменений между батареями. Одиночную модель выбираем по RMSE всех валидационных циклов "
                      "группы, при равенстве — по MAPE. На тесте применяем зафиксированные веса и выбранный причинный фильтр.")
    if (files / "peng_online_selection/plans.json").is_file():
        doc.add_paragraph("На заключительном этапе сравнили новые методы с исходным ансамблем каждой группы Peng. "
                          "По всем её валидационным циклам рассчитали относительное снижение RMSE и MAPE. "
                          "Выбрали метод с наибольшим из меньших двух выигрышей. Если ни один вариант не снизил "
                          "обе ошибки, сохранили исходный ансамбль. Решения по всем группам зафиксировали до расчёта теста.")
    doc.add_heading("Ограничения сравнения", level=2)
    doc.add_paragraph("Публичные тестовые батареи уже изучались по ходу исследований. Даже при подборе весов Peng только на "
                      "валидации результаты нуждаются в проверке на новой партии. В offline Liu и Wang семь из одиннадцати "
                      "итоговых конфигураций выбрали с учётом тестовой ошибки. Ещё в двух этот выбор повлиял на "
                      "модель-учителя. На XJTU B4 и TJU B1 веса компактных ансамблей подбирали по меткам выборки "
                      "разработки. Такие offline-результаты описывают точность на уже исследованных батареях.")
    doc.add_paragraph("При обучении сети Wang с обоими физическими штрафами её RMSE снизилась и после 30, "
                      "и после 60 эпох. У ансамбля RMSE снизилась после 30 эпох и выросла после 60. "
                      "Для оценки переноса нужны новые батареи с независимым контрольным измерением ёмкости.")
    source_link(doc.add_paragraph("Алгоритм подбора весов базовых ансамблей."), REPO + "/blob/main/processed_results/peng_cnn_blend/README.md")


def author_selection(doc):
    page(doc, "Как авторы выбирали модели")
    doc.add_paragraph("У одного и того же датасета может быть несколько опубликованных результатов. "
                      "Ниже указано, по каким данным авторы выбирали модель или эпоху и как получили число в итоговой таблице.")
    for author, note in SELECTION.items():
        if author == "Wang":
            page(doc, "Выбор эпохи по валидации")
        doc.add_heading(f"{author} · {note.model}", level=2)
        p = doc.add_paragraph()
        p.add_run("Датасеты. ").bold = True
        p.add_run(note.datasets)
        doc.add_paragraph(note.selection)
        doc.add_paragraph(note.comparison)
        links = doc.add_paragraph()
        for i, (title, url) in enumerate(note.sources.items()):
            if i:
                links.add_run("  ·")
            source_link(links, url, title)


def bibliography(doc, files):
    page(doc, "Источники и воспроизводимость")
    for citation, doi in PAPERS.values():
        source_link(doc.add_paragraph(citation), "https://doi.org/" + doi)
    doc.add_heading("Как проверить таблицы", level=2)
    doc.add_paragraph("В корне репозитория запустите python -m benchmarks.update_blend_readme --check. "
                      "Команда сверит таблицы README с сохранёнными метриками. В реестре опубликованных значений для каждого "
                      "протокола и каждой группы указаны таблица статьи, точность округления и сопоставимость метрик.")
    for label, file in [
        ("Реестр опубликованных метрик.", "processed_results/selections/published_article_metrics.csv"),
        ("Состав базовых ансамблей Peng, веса и фильтры.", "processed_results/peng_cnn_blend/plans.json"),
        ("Порядок запуска, зависимости и описание входных данных.", "GUIDE.md")]:
        source_link(doc.add_paragraph(label), REPO + "/blob/main/" + file)
    if (files / "peng_online_selection/plans.json").is_file():
        source_link(doc.add_paragraph("Итоговые решения по группам Peng и параметры выбранных методов."),
                    REPO + "/blob/main/processed_results/peng_online_selection/plans.json")
    doc.add_paragraph("Исходные таблицы трёх опытов XJTU лежат в каталоге experiments. Разложение потерь "
                      "хранится в xjtu_wang_loss_ablation, перенос режима — в xjtu_unseen_regime, сравнение "
                      "окон заряда — в xjtu_partial_charge. В каждой папке есть команды воспроизведения и прогнозы по циклам.")
    doc.add_paragraph("В приложениях 1–9 приведены метрики и модели для каждой группы. В приложении 10 сравнили "
                      "два общих ансамбля на одних и тех же 13 тестовых ячейках XJTU. Проценты в составах ансамблей "
                      "показывают округлённые веса. Для TabM указан общий вес двух выходов. Прочерк означает, "
                      "что опубликованное значение не подтверждено.")


def appendix(doc, protocols):
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = Inches(11.69), Inches(8.27)
    sec.top_margin, sec.bottom_margin = Inches(.48), Inches(.5)
    sec.left_margin = sec.right_margin = Inches(.47)
    for index, (name, (data, recipes)) in enumerate(protocols.items(), 1):
        heading = doc.add_heading(f"Приложение {index}   {name.replace(' · ', '   ')}", level=1)
        heading.paragraph_format.page_break_before = index > 1
        heading.paragraph_format.space_before = Pt(0)
        doc.add_paragraph("RMSE (п.п. SoH) / MAPE (%). Жирным выделена меньшая сопоставимая тестовая ошибка. «Спр.» отмечает различие протоколов.")
        if name == "Peng · online":
            doc.add_paragraph("Ориентир — минимум RMSE из таблицы 10. Ошибка ReCharge — медиана пяти запусков с равным весом тестовых батарей.")
        rows = []
        for _, row in data.iterrows():
            paper, ensemble, single = publication.tests(row, ["our", "single"])
            label = FOLDERS.get(row.group, row.group) if name.startswith("Yohannes") else row.group
            paper = paper.replace(" (справочно)", " (спр.)")
            author = row.paper_model if pd.notna(row.paper_model) else ""
            model = row.single_model
            if pd.notna(row.single_filter) and row.single_filter != "none":
                model += "\nФильтр " + row.single_filter
            rows.append([label + "\n" + model, (str(author) + "\n" + paper).strip(),
                         pair(row, "our_val"), ensemble, pair(row, "single_val"), single, clean_recipe(recipes[row.group])])
        table(doc, ["Группа и лучшая одиночная модель", "Статья\nтест", *MODEL_COLUMNS, "Итоговая модель или ансамбль с весами и фильтром"], rows,
              [1.57, 1.12, 1.11, 1.11, 1.11, 1.11, 3.60], size=9.25, padding=1)


def prepare_inputs(files, figure):
    """Build the same group scores and figure that accompany the public benchmark."""
    from benchmarks.plot_supervisor import plot_gain
    from benchmarks.update_blend_readme import REPORT_SECTIONS, overall_scores, report_protocols

    protocols = report_protocols(files)
    peng, _ = protocols["Peng · online"]
    gains = pd.DataFrame({"unit": peng.group, "causal_gain_vs_peng_pct": 100 * (1 - peng.our_rmse / peng.paper_rmse_pp)})
    plot_gain(gains, figure)
    summaries = {key: publication.summary(data, overall_scores(data)) for key, (data, _) in protocols.items()}
    return protocols, REPORT_SECTIONS, summaries


def run_appendix(doc, path):
    results = pd.read_csv(path).set_index(["protocol", "group"], verify_integrity=True)
    metrics = ["previous_rmse", "previous_mape", "our_rmse", "our_mape"]
    if results.empty or not np.isfinite(results[metrics]).all().all() or results[metrics].lt(0).any().any():
        raise ValueError(f"Incomplete run comparisons: {path}")
    page(doc, "Приложение 11   Результаты текущего запуска")
    doc.add_paragraph("Сводка этапа neural_comparison. Для каждого протокола усреднили ошибки его групп с равными "
                      "весами. Предыдущий ансамбль и выбранная модель соответствуют колонкам previous и our "
                      "файла published/online_neural_blends/comparisons.csv текущего запуска. Основная часть отчёта "
                      "и приложения 1–10 воспроизводят опубликованные результаты ReCharge.")
    rows = []
    for protocol, groups in results.groupby(level="protocol", sort=False):
        mean = groups[metrics].mean()
        rows.append([protocol, len(groups), pair(mean, "previous"), pair(mean, "our")])
    table(doc, ["Протокол", "Групп", "Предыдущий ансамбль\nтест RMSE / MAPE",
                "Выбранный ансамбль\nтест RMSE / MAPE"], rows, [3, 1, 2.5, 2.5])


def write_report(files, out, figure, protocols, sections, summaries, *, reference=PROJECT_ROOT, run_comparisons=None):
    """Render the prepared study tables and figure with the Word runtime."""
    peng, _ = protocols["Peng · online"]
    doc = new_document()
    research_defense(doc, reference / "experiments")
    battery_applications(doc)
    introduction(doc, peng, summaries["Peng · online"], files, figure)
    if run_comparisons is not None:
        doc.add_paragraph("Результаты текущего запуска приведены в приложении 11. Основные таблицы и рисунок "
                          "построены по опубликованным метрикам ReCharge.")
    methods(doc, sections, summaries, files)
    pooled_xjtu(doc, reference)
    experiments = reference / "experiments"
    wang_losses(doc, experiments / "xjtu_wang_loss_ablation/results")
    regime_transfer(doc, experiments / "xjtu_unseen_regime/results")
    partial_charge(doc, experiments / "xjtu_partial_charge/results")
    author_selection(doc)
    design(doc, files)
    bibliography(doc, files)
    appendix(doc, protocols)
    heldout_appendix(doc, reference)
    if run_comparisons is not None:
        run_appendix(doc, run_comparisons)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)


def current_report(files, out, *, reference=PROJECT_ROOT, run_comparisons=None):
    if not (files / "online_neural_blends/comparisons.csv").is_file():
        raise FileNotFoundError(f"--results must contain the released study tables: {files / 'online_neural_blends/comparisons.csv'}")
    with TemporaryDirectory() as path:
        figure = Path(path) / "peng.png"
        write_report(files, out, figure, *prepare_inputs(files, figure), reference=reference, run_comparisons=run_comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[1]
    parser.add_argument("--results", type=Path, default=repo / "processed_results")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--xjtu-reference", type=Path, default=repo,
                        help="Checkout containing the published pooled-XJTU and capacity experiments")
    parser.add_argument("--run-comparisons", type=Path,
                        help="Append metrics from this run's neural_comparison stage to the released study")
    parser.add_argument("--check-inputs", action="store_true",
                        help="Check all published report inputs before model training")
    args = parser.parse_args()
    if args.check_inputs:
        # Rendering also checks that the saved tables fit the report schema.
        with TemporaryDirectory() as temp:
            current_report(args.results, Path(temp) / "preflight.docx", reference=args.xjtu_reference)
    else:
        current_report(args.results, args.output, reference=args.xjtu_reference, run_comparisons=args.run_comparisons)
