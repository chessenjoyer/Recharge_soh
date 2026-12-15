"""Three XJTU experiments with distinct evaluation populations."""

import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches

from results_analysis_code.word_tables import number, page, table


def error_pair(row, prefix=""):
    return f"{number(row[prefix + 'rmse_pp'])} / {number(row[prefix + 'mape_pct'])}"


def wang_losses(doc, results):
    scores = pd.read_csv(results / "summary.csv").query("stage == 'oof'").set_index(
        ["variant", "endpoint"], verify_integrity=True)
    page(doc, "Вклад физических ограничений Wang")
    doc.add_paragraph("Сеть Wang PINN4SOH обучали на парах последовательных циклов. В четырёх вариантах "
                      "меняли только функцию потерь. Штраф за динамику связывает производную прогноза по возрасту "
                      "с выходом второй обучаемой сети. Штраф за направление учитывает знак изменения SoH "
                      "между двумя обучающими измерениями, включая кратковременное восстановление.")
    doc.add_paragraph("В каждом из трёх разбиений оценивали 14 целиком отложенных батарей. "
                      "Во внешней валидации каждая из 42 батарей имеет одинаковый вес. В ансамбле долю Wang "
                      "зафиксировали на уровне 14% и сохранили прежние прогнозы остальных четырёх моделей.")
    rows = []
    for variant, label in [("data", "Ошибка по наблюдениям"), ("dynamics", "+ динамика"),
                           ("direction", "+ направление"), ("both", "+ оба штрафа")]:
        rows.append([label, error_pair(scores.loc[variant, "wang"]), error_pair(scores.loc[variant, "blend"])])
    table(doc, ["Функция потерь", "Wang на валидации\nRMSE / MAPE",
                "Ансамбль на валидации\nRMSE / MAPE"], rows, [2.28, 2.2, 2.25])
    doc.add_picture(str(results / "wang_loss_by_fold.png"), width=Inches(6.38))
    doc.add_paragraph("Рисунок 2. При ранней остановке наибольшая разница приходится на одно разбиение.", style="Caption")
    fixed = pd.read_csv(results / "fixed_epochs/summary.csv").set_index(["epochs", "endpoint"], verify_integrity=True)
    doc.add_paragraph(f"При одинаковом числе эпох оба штрафа снизили RMSE отдельной сети на "
                      f"{number(-fixed.loc[(30, 'wang'), 'delta_rmse_pp'], 3)} п.п. после 30 эпох и на "
                      f"{number(-fixed.loc[(60, 'wang'), 'delta_rmse_pp'], 3)} п.п. после 60. "
                      "У ансамбля RMSE снизилась после 30 эпох и выросла после 60. "
                      "На 13 ранее изучавшихся тестовых батареях 95%-й парный бутстрэп-интервал изменения "
                      "RMSE ансамбля включает ноль.")


def regime_transfer(doc, results):
    scores = pd.read_csv(results / "matched_control_mode.csv").set_index("group", verify_integrity=True)
    row = scores.loc["macro"]
    page(doc, "Перенос на новый режим эксплуатации")
    doc.add_paragraph("На 42 батареях разработки по очереди исключали из обучения каждый из шести режимов XJTU. "
                      "В парном контроле тот же CatBoost оценили на тех же циклах с примерами целевого режима "
                      "в обучении. Для сравниваемой пары совпадают число обучающих батарей и seed 0. "
                      "При замене батарей число обучающих циклов меняется. 13 тестовых батарей Peng здесь не участвовали.")
    table(doc, ["Режим оценочной батареи в обучении", "RMSE, п.п. SoH", "MAPE, %"],
          [[label, number(row[prefix + "_rmse_pp"]), number(row[prefix + "_mape_pct"])]
           for prefix, label in [("seen", "Есть другие батареи того же режима"),
                                 ("unseen", "Режим целиком исключён")]], [3.45, 1.65, 1.63])
    cycles = f"{int(row.rows):,}".replace(",", " ")
    doc.add_paragraph(f"На {int(row.cells)} батареях и {cycles} циклах исключение режима повысило RMSE в среднем "
                      f"на {number(row.rmse_transfer_penalty_pct, 1)}%, MAPE — на {number(row.mape_transfer_penalty_pct, 1)}%. "
                      "Сначала считали ошибки каждой батареи, затем усредняли их внутри режима. "
                      "В итоговом сравнении все шесть режимов имеют одинаковый вес.")
    doc.add_picture(str(results / "catboost_regime_transfer.png"), width=Inches(6.35))
    doc.add_paragraph("Рисунок 3. Сильнее всего RMSE выросла в RW и 2C. На R3 исключение режима снизило ошибку.", style="Caption")
    macro = pd.read_csv(results / "macro.csv").set_index("model", verify_integrity=True)
    doc.add_paragraph("В отдельном опыте на исключённых режимах веса подбирали по другим режимам обучения. "
                      "После усреднения по батареям каждого режима брали медиану трёх запусков и среднее шести режимов. "
                      f"RMSE / MAPE составили {error_pair(macro.loc['catboost'])} для CatBoost и "
                      f"{error_pair(macro.loc['blend_physics'])} для ансамбля, в который разрешили включать PI-MLP. Штраф этой сети ограничивает рост прогноза "
                      "на интервале в 16 циклов. Сеть получила вес 5% только для 2C.")


def partial_charge(doc, results):
    metrics = pd.read_csv(results / "metrics.csv").query(
        "cohort == 'common' and regime == 'ALL' and model == 'CatBoost'").set_index(
            ["split", "window"], verify_integrity=True)
    coverage = pd.read_csv(results / "coverage.csv").query(
        "scope == 'common' and split == 'test' and regime == 'ALL'").set_index("window", verify_integrity=True)
    page(doc, "Оценка SoH по началу зарядки")
    doc.add_paragraph("В архиве XJTU восстановили ход зарядки от первого положительного тока. Вход CatBoost — "
                      "напряжение, ток и время на 12 отметках принятого заряда и сам объём окна. "
                      "Модель получает только измерения, доступные к порогу. Возраст, номер батареи и её "
                      "разрядная ёмкость в признаки не входят.")
    rows = []
    for window, label in [("q10", "0,10 А·ч"), ("q25", "0,25 А·ч"), ("q50", "0,50 А·ч"), ("full", "Вся стадия")]:
        rows.append([label, number(coverage.loc[window, "time_median_s"] / 60, 2),
                     error_pair(metrics.loc["development_oof", window], "macro_"),
                     error_pair(metrics.loc["test", window], "macro_")])
    table(doc, ["Принятый заряд", "Медиана, мин", "Валидация\nRMSE / MAPE", "Тест\nRMSE / MAPE"],
          rows, [1.32, 1.27, 2.08, 2.06], size=9.8)
    for row in doc.tables[-1].rows:
        row.cells[1].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Все окна и модели оценены на одних и тех же 5 585 циклах 13 ранее изучавшихся тестовых батарей. "
                      "На 42 батареях разработки использованы 17 558 циклов и три групповых разбиения. "
                      "RMSE дана в п.п. SoH, MAPE в процентах. Каждая батарея имеет равный вес.")
    doc.add_picture(str(results / "partial_charge_windows.png"), width=Inches(6.38))
    doc.add_paragraph("Рисунок 4. Время определяется режимом зарядки. Переход от 0,10 до 0,25 А·ч снизил "
                      "тестовую RMSE у всех 13 батарей, от 0,25 до 0,50 А·ч — у восьми.", style="Caption")
    target_audit = pd.read_csv(results / "target_audit.csv").set_index("regime", verify_integrity=True)
    errors = ", ".join(f"{group} — {number(target_audit.loc[group, 'absolute_raw_discharge_diff_median_ah'], 3)}"
                       for group in ["R3", "RW", "satellite"])
    doc.add_paragraph("Эталон для трёх опытов XJTU — опубликованная ёмкость Wang, делённая на 2 А·ч. "
                      "Для 2C, 3C и R2.5 она совпадает с разрядной ёмкостью исходного цикла. "
                      f"В остальных режимах медианное абсолютное расхождение в А·ч составило {errors}. "
                      "Оценки характеризуют воспроизведение ретроспективной метки на сопоставленных циклах. "
                      "Точность на полевых зарядках и батареях иной химии остаётся открытым вопросом.")
