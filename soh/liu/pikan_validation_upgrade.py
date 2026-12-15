"""Compare extrapolating PIKAN features and two validation protocols."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from soh.liu.pikan_all_blend_subsets import round_simplex
from soh.liu.pikan_causal_blend_search import profiles, scoreable
from soh.liu.pikan_group_ensembles import (
    EnsembleSearch,
    candidate_predictions,
    context,
    fit_opt,
    freeze_all,
    is_pikan,
    write_json,
)
from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts
from soh.liu.pikan_table71 import cell_files
from soh.liu.pikan_table71_blends import training_rows
from soh.liu.pikan_table71_filters import apply_filter
from recharge_baseline.pikan_catboost import author_module
from soh.constants import (
    AUTHOR_HONEST_BLENDS_MAX_PAIRS as MAX_PAIRS,
    CAUSAL_BLEND_SEARCH_POLICIES as POLICIES,
    GROUP_ENSEMBLES_OPT as OPT,
    GROUP_ENSEMBLES_OUT as PREVIOUS,
    LIU_COHORTS as COHORTS,
    TABLE71_BLENDS_NAMES as NAMES,
    VALIDATION_UPGRADE_OUT as OUT,
    VALIDATION_UPGRADE_SNAPSHOTS as SNAPSHOTS,
    VALIDATION_UPGRADE_SOFT_OPT as SOFT_OPT,
)


def soft_age_scale(train, test):
    """Keep a bounded, monotone age feature beyond the training range."""
    stats = pd.DataFrame(train)
    med = stats.median().fillna(0).to_numpy(dtype=np.float32)
    low, high = stats.quantile([.02, .98]).to_numpy(dtype=np.float32)
    span = high - low
    spread = np.where(np.isfinite(span) & (span > 1e-10), span / 2, 1.)
    transformed = []
    for x in (train, test):
        z = (np.where(np.isfinite(x), x, med) - med) / spread
        soft = z / (1. + np.abs(z))
        age = np.maximum(x[:, -1], 0)
        soft[:, -1] = 1. - 2. / (1. + age / max(1., float(high[-1])))
        transformed.append(soft.astype(np.float32))
    return transformed


def adjacent_development_pairs(data):
    cell = data.cell.to_numpy()
    cycle = data.cycle.to_numpy()
    eligible = scoreable(data)
    return np.flatnonzero((cell[:-1] == cell[1:]) & (np.diff(cycle) == 1) & eligible[:-1] & eligible[1:])


def within_cell_split(data, mode):
    """Return pairs for the paper-style diagnostic or a purged per-cell suffix."""
    left = adjacent_development_pairs(data)
    if mode == "random_pairs":
        train, valid = train_test_split(left, test_size=.2, random_state=420)
        return np.sort(train), np.sort(valid)
    if mode != "blocked_suffix":
        raise ValueError(f"Unknown split {mode!r}")
    train, valid = [], []
    for ids in data.groupby("cell", sort=False).indices.values():
        split = ids[int(len(ids) * .8)]
        pairs = left[(left >= ids[0]) & (left < ids[-1])]
        train.extend(pairs[pairs + 1 < split])
        valid.extend(pairs[pairs >= split])
    return np.asarray(train, dtype=int), np.asarray(valid, dtype=int)


def development(label):
    dataset, batch, group, nominal = COHORTS[NAMES.index(label)]
    development_paths, test_paths = cell_files(dataset, batch, group)
    assert set(development_paths).isdisjoint(test_paths)
    data, inputs = profiles(development_paths, nominal, with_targets=True)
    return data, inputs["CatBoost_raw"][:, :17], test_paths, nominal


def fit(model_class, data, x, held, *, pairs=None, device="cuda"):
    return fit_opt(model_class, data, x, held, snapshots=SNAPSHOTS, transform=soft_age_scale,
                   pair_indices=pairs, device=device)


def train(label, model_class):
    folder = OUT / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "grouped_predictions.npz"
    if path.exists():
        return
    data, x, _, _ = development(label)
    old = json.loads((PREVIOUS / label / "selection.json").read_text(encoding="utf-8"))
    folds = data.cell.map(old["folds"]).to_numpy()
    assert set(folds) == {1, 2, 3}
    estimates = {k: np.full(len(data), np.nan) for k in (*map(str, SNAPSHOTS), "mean")}
    for n in (1, 2, 3):
        held = folds == n
        dev = data.loc[~held].reset_index(drop=True)
        assert set(dev.cell).isdisjoint(data.loc[held, "cell"])
        for name, forecast in fit(model_class, dev, x[~held], x[held]).items():
            estimates[name][held] = forecast
        print(f"{label}: soft-age PIKAN validation fold {n}/3", flush=True)
    assert all(np.isfinite(a).all() for a in estimates.values())
    np.savez_compressed(path, cells=data.cell.to_numpy(dtype=str), cycle=data.cycle.to_numpy(), folds=folds, **estimates)


def diagnostic(label, model_class):
    folder = OUT / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "within_cell_validation.csv"
    if path.exists():
        return
    data, x, _, _ = development(label)
    rows = []
    for mode in ("random_pairs", "blocked_suffix"):
        train_index, val = within_cell_split(data, mode)
        used = training_rows(train_index, MAX_PAIRS)
        validation_endpoints = np.unique(np.r_[val, val + 1])
        training_endpoints = np.unique(np.r_[used, used + 1])
        overlap = np.intersect1d(training_endpoints, validation_endpoints)
        if mode == "blocked_suffix":
            assert not len(overlap)
        y = data.target.to_numpy(dtype=float)[val]
        forecasts = fit(model_class, data, x, x[val], pairs=(used, used + 1))
        for name, p in forecasts.items():
            error = p - y
            rows.append(dict(label=label, protocol=mode, snapshot=name, train_pairs=len(used), validation_pairs=len(val),
                             validation_endpoints=len(validation_endpoints), endpoints_also_in_training=len(overlap),
                             rmse_pp=100 * np.sqrt(np.mean(error**2)), mape_pct=100 * np.mean(np.abs(error / y))))
        print(f"{label}: {mode}, shared endpoints {len(overlap)}/{len(validation_endpoints)}", flush=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def soft_predictions(folder, data, fold):
    with np.load(folder / "grouped_predictions.npz", allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache["cells"], data.cell.to_numpy(dtype=str))
        np.testing.assert_array_equal(cache["cycle"], data.cycle.to_numpy())
        np.testing.assert_array_equal(cache["folds"], data.cell.map(fold).to_numpy())
        return {name: cache[name] for name in (*map(str, SNAPSHOTS), "mean")}


def exact_recipe(search, weights):
    ids = tuple(i for i, name in enumerate(search.names) if name in weights)
    weights_here = np.array([weights[search.names[i]] for i in ids])
    cost, rmse, mape, worst = search.statistics(ids, [weights_here])[0]
    return dict(model_set=" + ".join(weights), model_count=len(ids), weights_pct=weights,
                validation_cost=float(cost), validation_rmse=float(rmse),
                validation_mape=float(mape), worst_fold_ratio=float(worst))


def stable_gain(frame, predictions, old, new):
    def residual(recipe):
        prediction = sum(predictions[name] * (weight / 100) for name, weight in recipe["weights_pct"].items())
        return prediction - frame.target.to_numpy()

    old_error, new_error = residual(old), residual(new)
    target = frame.target.to_numpy()
    differences = []
    for ids in frame.groupby("cell", sort=False).indices.values():
        a, b, y = old_error[ids], new_error[ids], target[ids]
        rmse = 100 * (np.sqrt(np.mean(b*b)) - np.sqrt(np.mean(a*a)))
        mape = 100 * np.mean((np.abs(b) - np.abs(a)) / y)
        differences.append(.5 * (rmse / old["validation_rmse"] + mape / old["validation_mape"]))
    difference = np.asarray(differences)
    upper = difference.mean() + difference.std(ddof=1) / np.sqrt(len(difference))
    return float(upper)


def shrink_weights(old, new, alpha):
    keys = tuple(dict.fromkeys((*old, *new)))
    if len(keys) > 10:
        return None
    values = np.array([(1 - alpha) * old.get(name, 0) + alpha * new.get(name, 0) for name in keys])
    return dict(zip(keys, map(int, round_simplex(values / 100)), strict=True))


def select(label):
    folder = OUT / label
    path = folder / "selection.json"
    if path.exists():
        return
    data, _, fold, base, _, _ = context(label)
    frame, pool, _ = candidate_predictions(label, data, fold, base, save_ranking=False)
    kept = scoreable(data)
    raw = soft_predictions(folder, data, fold)
    variants = {(snap, policy): apply_filter(data, p, policy)[kept]
                for snap, p in raw.items() for policy in POLICIES}
    bank = Validation(frame, fold, {**pool, **variants})
    cost, rmse, mape, _ = bank.costs(np.eye(bank.error.shape[1]), 1)
    candidates = [dict(snapshot=snap, filter=policy, cost=float(cost[i]), rmse_pp=float(rmse[i]), mape_pct=float(mape[i]))
                  for i, (snap, policy) in enumerate(variants, len(pool))]
    candidates.sort(key=lambda x: (x["cost"], x["rmse_pp"], x["snapshot"], x["filter"]))
    chosen = candidates[0]
    pool[SOFT_OPT] = variants[chosen["snapshot"], chosen["filter"]]
    pd.DataFrame(candidates).to_csv(folder / "soft_opt_validation.csv", index=False)

    prior_data = (PREVIOUS / label / "selection.json").read_bytes()
    prior = json.loads(prior_data)
    search = EnsembleSearch(Validation(frame, fold, pool), tuple(pool))
    old = exact_recipe(search, next(row["weights_pct"] for row in prior["subsets"] if row["recipe"] == "wide_pikan"))
    archived = [row for row in prior["subsets"] if row["model_count"] >= 2]
    ranked = search.run(archived, additional_requirements=(lambda w: SOFT_OPT in w,))
    eligible = [row for row in ranked if 5 <= row["model_count"] <= 10
                and (is_pikan(row["weights_pct"]) or SOFT_OPT in row["weights_pct"])]
    best = eligible[0]
    new = next(row for row in eligible if SOFT_OPT in row["weights_pct"])
    guarded = old
    alternatives = [old, best, new]
    for alpha in (.25, .5, .75):
        blend = shrink_weights(old["weights_pct"], best["weights_pct"], alpha)
        if blend:
            alternatives.append(exact_recipe(search, blend))
    comparisons = []
    for row in alternatives:
        upper = stable_gain(frame, pool, old, row)
        comparisons.append(row | {"paired_change_plus_se": upper})
        if upper < 0 and search.rank(row) < search.rank(guarded):
            guarded = row
    recipes = [(old, "incumbent"), (best, "best_grouped"), (new, "best_with_soft_opt"), (guarded, "guarded"),
               (exact_recipe(search, {OPT: 100}), "previous_opt"), (exact_recipe(search, {SOFT_OPT: 100}), "soft_opt")]
    snapshot_checks = {}
    diagnostic_path = folder / "within_cell_validation.csv"
    if diagnostic_path.is_file():
        for mode, group in pd.read_csv(diagnostic_path).groupby("protocol", sort=True):
            snap = str(group.sort_values("rmse_pp").iloc[0].snapshot)
            candidate = f"soft_opt_{mode}"
            snapshot_checks[candidate] = snap
            pool[candidate] = raw[snap][kept]
        search = EnsembleSearch(Validation(frame, fold, pool), tuple(pool))
        recipes.extend((exact_recipe(search, {name: 100}), name) for name in snapshot_checks)
    pd.DataFrame(comparisons).to_csv(folder / "guard_comparison.csv", index=False)
    write_json(path, dict(label=label, development_cells=sorted(data.cell.unique()),
                          prior_sha256=hashlib.sha256(prior_data).hexdigest(), n_subsets=len(ranked), snapshots=SNAPSHOTS,
                          candidate_names=tuple(pool), soft_opt=chosen, diagnostic_snapshots=snapshot_checks,
                          subsets=[row | {"recipe": name} for row, name in recipes]))
    print(f"{label}: {len(ranked)} subsets. Best soft-Opt weight: {best['weights_pct'].get(SOFT_OPT, 0)}%. "
          f"Guarded switched: {old['weights_pct'] != guarded['weights_pct']}", flush=True)


def test(label, model_class):
    folder = OUT / label
    metric_path = folder / "all_subset_metrics.csv"
    if metric_path.exists():
        return
    payload = (folder / "selection.json").read_bytes()
    locked = json.loads(payload)
    prior = PREVIOUS / label
    if hashlib.sha256((prior / "selection.json").read_bytes()).hexdigest() != locked["prior_sha256"]:
        raise ValueError(f"{label}: source ensemble changed")
    data, x, test_paths, nominal = development(label)
    held, z = profiles(test_paths, nominal, with_targets=False)
    pd.testing.assert_frame_equal(held, pd.read_csv(prior / "test_rows_without_labels.csv"), check_exact=True)
    assert sorted(data.cell.unique()) == locked["development_cells"] and set(data.cell).isdisjoint(held.cell)
    with np.load(prior / "base_predictions_without_labels.npz", allow_pickle=False) as cached:
        predictions = dict(zip(cached["candidate_names"].tolist(), cached["base"].T, strict=True))
    forecasts = fit(model_class, data, x, z["CatBoost_raw"][:, :17])
    soft = locked["soft_opt"]
    predictions[SOFT_OPT] = apply_filter(held, forecasts[soft["snapshot"]], soft["filter"])
    predictions.update({name: forecasts[snap] for name, snap in locked["diagnostic_snapshots"].items()})
    names = tuple(locked["candidate_names"])
    evaluate_forecasts(label, names, payload, held, {name: predictions[name] for name in names}, test_paths, folder)


def report():
    frozen = freeze_all(OUT)
    frames = []
    diagnostic_frames = []
    for name in NAMES:
        folder = OUT / name
        result = pd.read_csv(folder / "all_subset_metrics.csv")
        assert result.locked_sha256.eq(frozen[name]).all()
        frames.append(result)
        diagnostic_file = folder / "within_cell_validation.csv"
        if diagnostic_file.exists():
            diagnostic_frames.append(pd.read_csv(diagnostic_file))
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(OUT / "comparison.csv", index=False)
    if diagnostic_frames:
        pd.concat(diagnostic_frames, ignore_index=True).to_csv(OUT / "validation_protocols.csv", index=False)

    by_method = {name: part.set_index("label") for name, part in result.groupby("recipe")}
    incumbent = by_method["incumbent"]
    guarded = by_method["guarded"]
    best = by_method["best_grouped"]
    metrics = ["full_rmse", "full_mape"]

    def stats(rows, columns):
        return " / ".join(f"{rows[col]:.3f}".replace(".", ",") for col in columns)

    summary = []
    for rows, name in ((best, "Групповая валидация"), (guarded, "Проверка устойчивости")):
        difference = rows[metrics] - incumbent[metrics]
        improved = int((difference < -1e-9).all(axis=1).sum())
        worsened = int((difference > 1e-9).all(axis=1).sum())
        unchanged = int((difference.abs() <= 1e-9).all(axis=1).sum())
        wins = int(rows.both_below_table.sum())
        summary.append(f"- {name}. Обе тестовые метрики улучшились в {improved} группах, ухудшились в "
                       f"{worsened}, совпали в {unchanged}. Обе метрики ниже минимумов статьи в {wins} группах.")

    lines = [
        "# PIKAN Opt и валидация SoH по батареям",
        "",
        "Тестовые батареи совпадают с предыдущим экспериментом. Снимки модели, составы ансамблей и веса "
        "выбраны по данным разработки. Опубликованные веса PIKAN в расчёте не участвуют.",
        "",
        "## Ревью кода и изменения",
        "",
        "- Предыдущая нормализация обрезала индекс цикла при достижении обучающего 98-го процентиля. "
        "Старые циклы после этого порога получали одинаковое значение возраста. В SoftAge нормированный "
        "возраст остаётся монотонным, а масштаб рассчитывается на обучающей части.",
        "- Сравнены три снимка PIKAN Opt на 70, 95 и 120 эпохах и их среднее. Основной протокол "
        "использует прогнозы на целиком исключённых батареях. В контрольном протоколе эпоха выбирается "
        "по MSE внутри обучающих батарей.",
        "- Направленный перебор подмножеств может подобрать веса к отдельным валидационным батареям. "
        "В guarded-варианте переход к новому составу допускается, если среднее изменение ошибок по батареям "
        "остаётся отрицательным после прибавления одной стандартной ошибки. Это эвристика устойчивости.",
        "- Результаты по правилам авторской таблицы хранятся отдельно. В основном сравнении ниже "
        "MAPE рассчитан со знаменателем по фактическому SoH, метрики усреднены по батареям.",
        "",
        "## Метрики на тесте по всем наблюдаемым циклам",
        "",
        *summary,
        "",
        "В ячейках приведены RMSE в п.п. SoH и MAPE в %.",
        "",
        "| Группа | Прежний ансамбль | Выбранный по групповой валидации | С проверкой устойчивости |",
        "|---|---:|---:|---:|",
    ]
    for name in NAMES:
        lines.append(f"| {name} | {stats(incumbent.loc[name], metrics)} | {stats(best.loc[name], metrics)} | "
                     f"{stats(guarded.loc[name], metrics)} |")
    lines.extend(["", "## Режимы валидации внутри батарей", ""])
    for entry in diagnostic_frames:
        for mode, split in entry.groupby("protocol", sort=True):
            row = split.sort_values("rmse_pp").iloc[0]
            test = by_method[f"soft_opt_{mode}"].loc[row.label]
            lines.append(f"- {row.label}, {mode}. Общие циклы среди концов пар "
                         f"{row.endpoints_also_in_training}/{row.validation_endpoints}. "
                         f"Валидация {stats(row, ['rmse_pp', 'mape_pct'])}. Тест {stats(test, metrics)}.")
    lines.extend([
        "",
        "Случайный разрез пар сопоставим по принципу с открытым скриптом статьи. Соседние пары могут "
        "содержать одно измерение SoH по обе стороны разбиения. Для хронологического разреза внутри батареи "
        "пары на границе исключаются. Целиком отложенные батареи позволяют оценить качество на другом экземпляре.",
        "",
        "Код эксперимента находится в `scripts/batterylife/pikan_validation_upgrade.py`. "
        "Для запуска используются подготовленные данные и прогнозы предыдущего эксперимента. "
        "Порядок стадий — `train`, `diagnostic`, `select`, `test`, `report`.",
    ])
    report_path = OUT / "validation_upgrade_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cols = ["label", "recipe", *metrics, "author_rmse", "author_mape", "both_below_table"]
    print(result.loc[result.recipe.isin(["best_grouped", "guarded"]), cols].round(5).to_string(index=False), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("train", "diagnostic", "select", "test", "report"), required=True)
    cli.add_argument("--groups", choices=NAMES, nargs="+", default=NAMES)
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.stage in ("train", "diagnostic", "test"):
        module = author_module()
        module.device = "cuda"
    if args.stage == "test":
        freeze_all(OUT)
    with threadpool_limits(limits=2):
        if args.stage == "report":
            report()
        else:
            for label in args.groups:
                if args.stage == "train":
                    train(label, module.PIKAN_opt)
                elif args.stage == "diagnostic":
                    diagnostic(label, module.PIKAN_opt)
                elif args.stage == "select":
                    select(label)
                else:
                    test(label, module.PIKAN_opt)


if __name__ == "__main__":
    main()
