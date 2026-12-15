"""Published XJTU comparisons used in the supervisor's Word report."""

import json

import numpy as np
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

from results_analysis_code.word_tables import number, page, source_link, table


def cycle_count(value):
    return f"{int(value):,}".replace(",", " ")


def marked_pair(values, other):
    return " / ".join(f"**{number(x)}**" if x < y else number(x) for x, y in zip(values, other, strict=True))


def heldout_appendix(doc, root):
    capacity = root / "experiments/xjtu_capacity/results"
    selection = capacity / "selection.json"
    scores = pd.read_csv(capacity / "heldout_comparison.csv").set_index("group", verify_integrity=True)
    plan = json.loads(selection.read_text(encoding="utf-8"))
    weights, variants = plan["weights"], plan["variants"]
    if plan["external_test_scored"] is not False or set(variants) != set(weights) or not np.isclose(sum(weights.values()), 1):
        raise ValueError(f"Invalid pre-test ensemble selection in {selection}")
    metrics = ["previous_rmse_pp", "previous_mape_pct", "selected_rmse_pp", "selected_mape_pct"]
    average = scores[metrics].mean()
    before, after = average.iloc[:2].to_numpy(), average.iloc[2:].to_numpy()
    improvements = 100 * (1 - after / before)
    total = scores[["cells", "cycles"]].sum()
    winners = scores.selected_rmse_pp.lt(scores.previous_rmse_pp) & scores.selected_mape_pct.lt(scores.previous_mape_pct)
    worse = scores.selected_rmse_pp.gt(scores.previous_rmse_pp) & scores.selected_mape_pct.gt(scores.previous_mape_pct)
    page(doc, "Приложение 10   Сравнение общих ансамблей на XJTU")
    doc.add_paragraph(f"На тех же {total.cells} тестовых ячейках и {cycle_count(total.cycles)} циклах снижение средней "
                      f"RMSE составило {number(improvements[0], 2)}%, MAPE — {number(improvements[1], 2)}%. "
                      f"Обе ошибки снизились в {winners.sum()} из {len(scores)} режимов. "
                      + ("У прежнего ансамбля обе ошибки ниже в режимах "
                         + ", ".join(g.removeprefix("XJTU-") for g in scores.index[worse]) + "." if worse.any() else ""))
    rows = []
    for group, row in pd.concat([scores, pd.DataFrame([{**total.to_dict(), **average.to_dict()}], index=["Среднее"])]).iterrows():
        old, new = row[metrics[:2]].to_numpy(), row[metrics[2:]].to_numpy()
        rows.append([group.removeprefix("XJTU-"), int(row.cells), cycle_count(row.cycles), marked_pair(old, new), marked_pair(new, old)])
    table(doc, ["Режим XJTU", "Ячеек", "Циклов", "Прежний ансамбль на тесте\nRMSE / MAPE",
                "Новый ансамбль на тесте\nRMSE / MAPE"], rows, [1.48, .85, 1.05, 3.05, 3.05], size=10, padding=2)
    for row in doc.tables[-1].rows:
        for cell in row.cells[1:]:
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    note = doc.add_paragraph("RMSE приведена в процентных пунктах SoH, MAPE — в процентах. "
                             "Жирным выделена меньшая ошибка. В итоговой строке каждый режим имеет равный вес.")
    note.runs[0].font.size = Pt(9.5)
    doc.add_heading("Состав и проверка модели", level=2)
    names = {("tabpfn", "baseline"): "TabPFN", ("mlp", "width64"): "MLP со слоями 64–32",
             ("wang_pinn4soh", "baseline"): "Wang PINN4SOH", ("filter_catboost", "d9"): "CatBoost глубины 9",
             ("rbf_trend", "960centres"): "RBF с 960 центрами"}
    parts = [f"{names.get((model, variants[model]), model + ' ' + variants[model])} ({weight:.0%})"
             for model, weight in sorted(weights.items(), key=lambda item: -item[1])]
    doc.add_paragraph(f"На валидации по {plan['cells']} ячейкам выбрали настройки компонентов при фиксированных весах. "
                      "Во всех режимах действовал один состав: " + ", ".join(parts) + ".")
    doc.add_paragraph("В каждом из пяти запусков (seed 0–4) три изменённые модели заново обучали на ячейках разработки. "
                      "Для TabPFN и Wang PINN4SOH использовали сохранённые прогнозы того же запуска. "
                      "RMSE и MAPE считали по циклам каждой тестовой ячейки, затем усредняли по ячейкам режима. "
                      "В таблице приведена медиана пяти запусков для каждой метрики.")
    links = doc.add_paragraph()
    url = "https://github.com/chessenjoyer/Recharge_soh/blob/main/experiments/xjtu_capacity/results/"
    source_link(links, url + "selection.json", "Конфигурация до теста")
    links.add_run("   ·")
    source_link(links, url + "heldout_comparison.csv", "Тестовые результаты по режимам")
