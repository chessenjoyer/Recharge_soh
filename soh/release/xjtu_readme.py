"""Publish the pooled XJTU comparison from the released validation and test scores."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple


class HeldoutRow(NamedTuple):
    group: str
    cells: int
    cycles: int
    previous_rmse: float
    previous_mape: float
    selected_rmse: float
    selected_mape: float


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _roster(repo):
    return json.loads((repo / "experiments/xjtu_pooled/results/plan.json").read_bytes())["batteries"]


def _groups(rows, groups):
    by_group = {row["group"]: row for row in rows}
    if set(by_group) != set(groups) or len(rows) != len(groups):
        raise ValueError("Expected one XJTU result per regime")
    return by_group


def _pair(row, prefix=""):
    pair = tuple(float(row[prefix + key]) for key in ("rmse_pp", "mape_pct"))
    if not all(math.isfinite(value) and value >= 0 for value in pair):
        raise ValueError(f"Invalid XJTU metrics: {pair}")
    return pair


def _mean_pairs(pairs):
    return tuple(map(mean, zip(*pairs)))


def heldout_rows(repo: Path) -> list[HeldoutRow]:
    directory = repo / "experiments/xjtu_capacity/results"
    roster = _roster(repo)
    if len(roster) != 6:
        raise ValueError("Expected six XJTU regimes in the split")
    comparison = _groups(_read(directory / "heldout_comparison.csv"), roster)
    seed_rows = _read(directory / "heldout_by_seed.csv")
    if len(seed_rows) != len(roster) * 5:
        raise ValueError("Expected five runs for each XJTU regime")
    rows = []
    for group, split in roster.items():
        row = comparison[group]
        runs = [r for r in seed_rows if r["group"] == group]
        cells, cycles = int(row["cells"]), int(row["cycles"])
        if (cells != len(split["test"]) or cycles < cells or cells < 1
                or {r["seed"] for r in runs} != set("01234")
                or any((int(r["cells"]), int(r["cycles"])) != (cells, cycles) for r in runs)):
            raise ValueError(f"Inconsistent test coverage for {group}")
        values = (*_pair(row, "previous_"), *_pair(row, "selected_"))
        scores = [(*_pair(r, "previous_"), *_pair(r, "selected_")) for r in runs]
        if not all(math.isclose(v, median(col), abs_tol=1e-12) for v, col in zip(values, zip(*scores))):
            raise ValueError(f"Test metrics differ from the median of five runs for {group}")
        rows.append(HeldoutRow(group, cells, cycles, *values))
    average = HeldoutRow("Среднее", sum(r.cells for r in rows), sum(r.cycles for r in rows),
                         *map(mean, zip(*(r[3:] for r in rows))))
    return [*rows, average]


def format_number(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def _count(value):
    return f"{value:,}".replace(",", " ")


def _display(pair):
    return " / ".join(map(format_number, pair))


def _highlight(pair, best):
    if pair == best:
        return f"**{_display(pair)}**"
    return " / ".join(f"**{format_number(v)}**" if v == target else format_number(v)
                      for v, target in zip(pair, best))


def _gain(old, new, digits=1):
    return (format_number(100 * (1 - new / old), digits) + "%").replace("-", "−") if old else "—"


def _wins(before, after):
    return all(a < b for a, b in zip(after, before))


def _findings(rows):
    wins = sum(_wins(r[3:5], r[5:]) for r in rows)
    losses = [r.group.removeprefix("XJTU-") for r in rows if _wins(r[5:], r[3:5])]
    note = f"Обе ошибки снизились в {wins} из {len(rows)} режимов."
    if losses:
        note += " В режимах " + " и ".join(losses) + " обе ошибки ниже у прежнего ансамбля."
    return note


def update_block(path, marker, body, check):
    text = path.read_text(encoding="utf-8")
    start, end = f"<!-- {marker}:start -->", f"<!-- {marker}:end -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"Missing or duplicated {marker} markers in {path}")
    before, rest = text.split(start)
    existing, after = rest.split(end)
    block = "\n\n" + body + "\n\n"
    if existing != block:
        if check:
            raise ValueError(f"{path}: {marker} differs from the released metrics")
        path.write_text(before + start + block + end + after, encoding="utf-8", newline="\n")


def _main_results(rows, separate, peng):
    """Report each test comparison against its own reference."""
    reference = mean(float(separate[r.group]["test_selected_rmse_pp"]) for r in rows)
    shared = mean(r.selected_rmse for r in rows)
    paper = [float(r["paper_rmse_pp"]) for r in peng]
    ours = [float(r["test_selected_rmse_pp"]) for r in peng]
    wins = sum(a < b for a, b in zip(ours, paper, strict=True))
    return "\n".join([
        "Точность сравниваем по средней ошибке на тесте (RMSE, п.п. SoH). Чем меньше RMSE, тем точнее оценка.",
        "",
        "| Эксперимент | Базовый результат | ReCharge | Снижение RMSE |",
        "|---|---|---|---:|",
        f"| [XJTU, {len(rows)} режимов](#раздельное-и-общее-обучение-ансамблей-на-xjtu) "
        f"| {format_number(reference)} у раздельных ансамблей "
        f"| **{format_number(shared)}** у общего ансамбля | {_gain(reference, shared)} |",
        f"| [Peng, {len(peng)} групп](#peng-online) "
        f"| {format_number(mean(paper))} по лучшим результатам из таблицы 10 "
        f"| **{format_number(mean(ours))}** у раздельных ансамблей | {_gain(mean(paper), mean(ours))} |",
        "",
        f"В {wins} из {len(peng)} групп Peng ошибка ReCharge оказалась ниже лучшего результата из статьи. "
        "Для каждой группы мы выбрали свой ансамбль на валидации. "
        "Общий ансамбль проверили отдельно на шести режимах XJTU.",
    ])


def _training_summary(repo, rows, selection):
    groups = [r.group for r in rows]
    comparison = _groups(_read(repo / "experiments/xjtu_pooled_physics/results/comparison.csv"), groups)
    peng = _read(repo / "processed_results/peng_online_selection/comparison.csv")
    separate = _groups([r for r in peng if r["group"].startswith("XJTU-")], groups)
    tests = []
    for heldout in rows:
        row = comparison[heldout.group]
        reference = _pair(separate[heldout.group], "test_selected_")
        for actual, expected in [(_pair(row, "release_"), reference), (_pair(row, "shared_"), heldout[3:5])]:
            if not all(math.isclose(x, y, abs_tol=1e-12) for x, y in zip(actual, expected)):
                raise ValueError(f"Inconsistent test results for {heldout.group}")
        tests.append((reference, _pair(row, "test_"), heldout[3:5], heldout[5:]))
    avg = list(map(_mean_pairs, zip(*tests)))
    val = [_mean_pairs([_pair(separate[g], "val_selected_") for g in groups]),
           _mean_pairs([_pair(comparison[g], "val_") for g in groups]),
           _pair(selection["baseline"]), _pair(selection["selected"])]
    best_val, best_test = tuple(map(min, zip(*val))), tuple(map(min, zip(*avg)))
    wins = sum(_wins(scores[0], scores[-1]) for scores in tests)
    lines = [
        f"На {_count(sum(r.cycles for r in rows))} тестовых циклах общий ансамбль после настройки "
        f"снизил RMSE на **{_gain(avg[0][0], avg[-1][0])}**, а MAPE на **{_gain(avg[0][1], avg[-1][1])}** "
        f"относительно раздельных ансамблей. Обе ошибки снизились в {wins} из {len(rows)} режимов.",
        "",
        "| Обучение и веса | Валидация, RMSE / MAPE | Тест, RMSE / MAPE | Снижение RMSE на тесте |",
        "|---|---:|---:|---:|",
    ]
    labels = ["Отдельный ансамбль для каждого режима", "Общие модели, свои веса для каждого режима",
              "Общие модели и веса до настройки", "Общие модели и веса после настройки"]
    for i, label in enumerate(labels):
        change = _gain(avg[0][0], avg[i][0]) if i else "—"
        lines.append(f"| {label} | {_highlight(val[i], best_val)} | {_highlight(avg[i], best_test)} | {change} |")
    lines.extend(["", "<details>", "<summary>Результаты по режимам зарядки</summary>", "",
                  "| Режим | Ячеек | Раздельные ансамбли | Общий после настройки | Снижение RMSE | Снижение MAPE |",
                  "|---|---:|---:|---:|---:|---:|"])
    exceptions = []
    for heldout, scores in zip(rows, tests):
        old, new = scores[0], scores[-1]
        best = tuple(map(min, zip(old, new)))
        gains = " | ".join(_gain(a, b) for a, b in zip(old, new))
        name = heldout.group.removeprefix("XJTU-")
        lines.append(f"| {name} | {heldout.cells} | {_highlight(old, best)} | {_highlight(new, best)} | {gains} |")
        if _wins(new, old):
            exceptions.append(f"В режиме **{name}** точнее оказался раздельный ансамбль. "
                              f"Его RMSE составила {format_number(old[0])} п.п. против {format_number(new[0])} у общего.")
    lines.extend(["", "</details>"])
    for note in exceptions:
        lines.extend(["", note])
    return _main_results(rows, separate, peng), "\n".join(lines)


def _study_results(repo):
    root = repo / "experiments"
    wang = _read(root / "xjtu_wang_loss_ablation/results/summary.csv")
    transfer = _read(root / "xjtu_unseen_regime/results/matched_control_mode.csv")
    charge = root / "xjtu_partial_charge/results"
    scores, coverage = _read(charge / "metrics.csv"), _read(charge / "coverage.csv")

    def one(rows, **filters):
        matches = [row for row in rows if all(row[k] == v for k, v in filters.items())]
        if len(matches) != 1:
            raise ValueError(f"Expected one XJTU result for {filters}, found {len(matches)}")
        return matches[0]

    def wang_oof(variant):
        return _display(_pair(one(wang, stage="oof", endpoint="wang", variant=variant)))

    matched = one(transfer, group="macro")
    seen, unseen = (_display(_pair(matched, prefix)) for prefix in ("seen_", "unseen_"))
    lines = [
        "### Что дают физические ограничения",
        "",
        f"На 42 ячейках в трёх разбиениях сравнили три варианта Wang PINN4SOH. "
        f"При обучении только по меткам SoH сеть показала RMSE / MAPE {wang_oof('data')}. "
        f"После добавления штрафа за невязку динамики ошибки снизились до {wang_oof('dynamics')}. "
        f"С обоими штрафами получили **{wang_oof('both')}**. При усреднении у всех ячеек одинаковый вес.",
        "",
        "У отдельной сети оба штрафа вместе снижали ошибку и после 30, и после 60 эпох. "
        "В ансамбле с весом сети 14% эффект менялся. После 30 эпох ошибка снизилась, после 60 немного выросла. "
        "[Сравнение по эпохам и повторы на тесте](experiments/xjtu_wang_loss_ablation/README.md)",
        "",
        "### Что происходит на незнакомом режиме",
        "",
        f"Когда в обучении были другие ячейки того же режима, CatBoost получил RMSE / MAPE **{seen}**. "
        f"Когда режим целиком исключили из обучения, ошибки выросли до {unseen}. "
        "Сильнее всего RMSE выросла в RW и 2C, а в R3 снизилась.",
        "",
        "В обоих опытах использовали одни и те же тестовые циклы, одинаковое число обучающих ячеек и один seed (0). "
        "Шесть режимов усреднили с равными весами. В опыте участвовали только 42 ячейки из обучающей части XJTU. "
        "[Разбиения и результаты по режимам](experiments/xjtu_unseen_regime/README.md)",
        "",
        "### Сколько времени нужно наблюдать зарядку",
        "",
        "CatBoost оценивает SoH по току, напряжению и времени с начала зарядки. "
        "На валидации использовали 17 558 циклов 42 ячеек. На тесте для всех окон взяли одни и те же "
        "5 585 циклов 13 ячеек. Ошибки усреднили по ячейкам. Время в таблице — медиана по тестовым циклам.",
        "",
        "| Наблюдаемый заряд | Время на тесте, мин | Валидация, RMSE / MAPE | Тест, RMSE / MAPE |",
        "|---|---:|---:|---:|",
    ]
    for window, label in [("q10", "0,10 А·ч"), ("q25", "0,25 А·ч"), ("q50", "0,50 А·ч"), ("full", "Вся стадия заряда")]:
        common = dict(regime="ALL", window=window)
        time_row = one(coverage, **common, scope="common", split="test")
        minutes = format_number(float(time_row["time_median_s"]) / 60, digits=2)
        pairs = []
        for split in ("development_oof", "test"):
            row = one(scores, **common, cohort="common", model="CatBoost", split=split)
            pairs.append(_display(_pair(row, "macro_")))
        lines.append(f"| {label} | {minutes} | {pairs[0]} | {pairs[1]} |")
    return "\n".join(lines)


def update_xjtu_readmes(repo, check):
    *rows, avg = heldout_rows(repo)
    selection = json.loads((repo / "experiments/xjtu_capacity/results/selection.json").read_bytes())
    root = repo / "README.md"
    update_block(root, "xjtu-studies", _study_results(repo), check)
    headline, training = _training_summary(repo, rows, selection)
    update_block(root, "nir-results", headline, check)
    update_block(root, "xjtu-training", training, check)
    overview = (
        f"На валидации проверили {selection['n_alternatives']} "
        f"набор параметров для {selection['n_models']} моделей. В общем ансамбле изменили ширину слоёв MLP, "
        "глубину CatBoost и число центров RBF. Веса оставили прежними. "
        f"Относительно первой версии общего ансамбля тестовая RMSE снизилась ещё на "
        f"**{_gain(avg.previous_rmse, avg.selected_rmse, 2)}**. {_findings(rows)} "
        "[Результаты настройки](experiments/xjtu_capacity/README.md#сравнение-на-13-тестовых-батареях) · "
        "[Ошибки на валидации](experiments/xjtu_capacity/TABLES.md)"
    )
    update_block(root, "xjtu-capacity", overview, check)
    lines = [f"По сравнению с исходным общим ансамблем средняя RMSE на {_count(avg.cycles)} "
             f"тестовых циклах снизилась на **{_gain(avg.previous_rmse, avg.selected_rmse, 2)}**, "
             f"MAPE на **{_gain(avg.previous_mape, avg.selected_mape, 2)}**. {_findings(rows)} "
             "[Веса и параметры моделей](results/selection.json) выбрали на валидации.",
             "", "| Режим XJTU | Тестовых батарей | Циклов | Прежний ансамбль, тест RMSE / MAPE | Новый ансамбль, тест RMSE / MAPE |",
             "|---|---:|---:|---:|---:|"]
    for r in [*rows, avg]:
        old, new = r[3:5], r[5:]
        best = tuple(map(min, zip(old, new)))
        label = r.group.removeprefix("XJTU-") if r is not avg else "**Среднее шести режимов**"
        lines.append(f"| {label} | {r.cells} | {_count(r.cycles)} | {_highlight(old, best)} | {_highlight(new, best)} |")
    update_block(repo / "experiments/xjtu_capacity/README.md", "xjtu-heldout", "\n".join(lines), check)
