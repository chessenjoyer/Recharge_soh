"""Render the tables from the frozen recipes and saved validation/test scores."""

import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.xjtu_pooled_physics.blend import GROUPS, OUT

LABELS = {
    "liu_pikan_opt": "PIKAN_opt", "liu_pikan_medium": "PIKAN_medium", "liu_pinn_opt": "PINN_opt",
    "liu_pikan_small": "PIKAN_small", "liu_pikan_paired": "PIKAN_opt на парах",
    "wang_pinn4soh": "PINN4SOH", "zhao_pgkan": "PGKAN", "yohannes_pi_ekan": "IAW-PI-EKAN",
    "pi_transformer": "PI-Transformer", "transformer_no_physics": "Transformer", "tabpfn": "TabPFN",
    "catboost": "CatBoost", "ridge": "Ridge", "mlp": "MLP", "histgb": "HistGB",
    "pi_rbf_trend": "PI-RBF", "rbf_trend": "RBF", "sc_pinn_gru": "SC-GRU", "gru_no_physics": "GRU",
    "neural_exposure": "DamageNet", "exposure_damage": "линейный износ",
    "exposure_without_recovery": "износ без восстановления", "exposure_unconstrained": "свободная модель износа",
    "filter_catboost": "базовый CatBoost фильтра", "filter_data": "обычный нейрофильтр",
    "filter_physics": "физический нейрофильтр", "filter_recovery": "нейрофильтр с восстановлением",
}


def number(x):
    return f"{x:.4f}".replace(".", ",")


def pair(row, prefix):
    return number(row[prefix+"_rmse_pp"]) + " / " + number(row[prefix+"_mape_pct"])


def composition(weights):
    return ", ".join(f"{LABELS[name]} {w:.0%}" for name, w in sorted(weights.items(), key=lambda p: -p[1]))


def write(results):
    summary = pd.read_csv(results / "comparison.csv").set_index("group").loc[list(GROUPS)]
    score = pd.read_csv(results / "model_scores.csv").set_index(["group", "model"])
    plan = json.loads((results / "weights.json").read_bytes())
    lines = ["# Итоговые таблицы", "", "Все пары значений приведены в порядке **RMSE (п.п. SoH) / MAPE (%)**. "
             "Валидация объединяет циклы внутри группы. Для ансамбля это ошибка на данных подбора весов. На тесте батареи имеют равный вес внутри группы, "
             "затем берётся медиана пяти запусков. В строке среднего у каждого режима одинаковый вес.", "",
             "## Сравнение на тесте Peng", "",
             "| Режим | Peng, RMSE | Действующий ReCharge, тест | Общий ансамбль без физических ограничений, тест "
             "| Все кандидаты, веса по режиму, валидация | Те же веса по режиму, тест | Единые веса, тест |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for group, row in [*summary.iterrows(), ("Среднее", summary.mean(numeric_only=True))]:
        r = row.paper_rmse_pp
        paper = f"{r:.3f}".replace(".", ",") if group != "Среднее" else number(r)
        ours = pair(row, "test")
        shared = pair(row, "shared")
        if r < min(row.test_rmse_pp, row.shared_rmse_pp):
            paper = f"**{paper}**"
        if row.test_rmse_pp < r:
            ours = f"**{number(row.test_rmse_pp)}** / {number(row.test_mape_pct)}"
        if row.shared_rmse_pp < r:
            shared = f"**{number(row.shared_rmse_pp)}** / {number(row.shared_mape_pct)}"
        lines.append(f"| {group} | {paper} | {pair(row,'release')} | {pair(row,'no_physics')} | {pair(row,'val')} | {ours} | {shared} |")
    lines += ["", "В двух последних столбцах жирным выделена RMSE ниже опубликованной. У Peng выделены строки, где результат статьи лучше обоих вариантов смеси. "
              "У Peng в таблице 10 опубликована только RMSE. Модель Peng для каждой строки приведена ниже.", "",
              "## Модели и веса", "", "| Режим | Модель Peng | Лучшая одиночная на валидации | Одиночная, валидация | "
              "Одиночная, тест | Смешанный ансамбль и доли прогнозов |", "|---|---|---|---:|---:|---|"]
    for g, row in summary.iterrows():
        recipes = plan["groups"][g]
        name, = recipes["single"]
        single = score.loc[g, name]
        lines.append(f"| {g} | {row.paper_model} | {LABELS[name]} | {pair(single,'val')} | {pair(single,'test')} "
                     f"| {composition(recipes['mixed'])} |")
    lines += ["", "## Групповые и общие веса", "", "| Режим | Только физические кандидаты, тест "
              "| Один набор весов, валидация | Один набор весов, тест | Решение о замене действующего ансамбля групповым по валидации | Тест после решения |",
              "|---|---:|---:|---:|---|---:|"]
    for g, row in summary.iterrows():
        decision = "заменить общим ансамблем" if row.deployment_choice == "mixed" else "сохранить действующий"
        lines.append(f"| {g} | {pair(row,'physics')} | {pair(score.loc[g, 'shared'],'val')} | {pair(row,'shared')} | {decision} | {pair(row,'deployment')} |")
    lines += ["", "Общие веса для всех режимов — " + composition(plan["groups"][GROUPS[0]]["shared"]) + ".", "",
              "## Одиночные модели", "", "В каждой ячейке — результат пяти тестовых запусков. "
              "Валидационные результаты каждой модели приведены в [исходной таблице](results/model_scores.csv).", "",
              "| Модель | " + " | ".join(GROUPS) + " |", "|---|"+"---:|"*len(GROUPS)]
    for name in sorted(plan["physics"]+plan["controls"]):
        lines.append("| " + LABELS[name] + " | " + " | ".join(pair(score.loc[g, name], "test") for g in GROUPS) + " |")
    reference = pd.read_csv(results / "peng_pooled_reference.csv")
    reference = reference.loc[reference.matches_table10_model].set_index("group", verify_integrity=True)
    lines += ["", "## Та же модель Peng после объединения режимов", "",
              "В каждой строке проверяется модель, для которой в таблице 10 опубликована минимальная RMSE данного режима. "
              "В общем обучении у модели Peng сохраняется бюджет до 2 048 размеченных циклов. Явный идентификатор режима на вход не подаётся. "
              "Для сравнения в последнем столбце показан смешанный ансамбль ReCharge с весами данного режима.", "",
              "| Режим | Модель Peng и признаки | Статья, RMSE | Та же модель на общем XJTU, тест | Смешанный ReCharge, тест |",
              "|---|---|---:|---:|---:|"]
    for group in GROUPS:
        row = reference.loc[group]
        matched = pair(row, "test") if pd.notna(row.test_rmse_pp) else "нет прогона"
        lines.append(f"| {group} | {row.paper_model} | {number(row.paper_rmse_pp)} | {matched} | {pair(summary.loc[group], 'test')} |")
    lines += ["", "GBDT обучен через исходную функцию Peng. Для TabPFN с исходными признаками использованы сохранённые "
              "прогнозы общего обучения. Для satellite в статье выиграл TabPFN с историей. "
              "[Все варианты признаков и повторный запуск GBDT внутри каждого режима](results/peng_pooled_reference.csv)."]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("TABLES.md"))
    args = parser.parse_args()
    args.output.write_text(write(args.results), encoding="utf-8")
