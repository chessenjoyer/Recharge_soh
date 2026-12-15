"""Retrain PIKAN Opt on the article's development batteries and blend by cohort."""

import argparse
import hashlib
from itertools import combinations
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import TensorDataset

from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts, round_simplex
from soh.liu.pikan_author_honest_blends import (
    adjacent_pairs,
    author_class,
    causal_scale,
    fused_epoch,
    predict_author,
    wide_training,
)
from soh.liu.pikan_causal_blend_search import pair_errors, profiles, scoreable
from soh.liu.pikan_table71 import cell_files
from soh.liu.pikan_table71_filters import apply_filter
from recharge_baseline.pikan_catboost import author_module
from soh.constants import (
    AUTHOR_HONEST_BLENDS_AUTHOR_GRID as AUTHOR_GRID,
    AUTHOR_HONEST_BLENDS_OUT as MEDIUM,
    AUTHOR_HONEST_BLENDS_PIKAN as PIKAN,
    CAUSAL_BLEND_SEARCH_POLICIES as POLICIES,
    GROUP_ENSEMBLES_BEAM as BEAM,
    GROUP_ENSEMBLES_FILTERS as FILTERS,
    GROUP_ENSEMBLES_MED as MED,
    GROUP_ENSEMBLES_OPT as OPT,
    GROUP_ENSEMBLES_OPT_SNAPSHOTS as OPT_SNAPSHOTS,
    GROUP_ENSEMBLES_OUT as OUT,
    GROUP_ENSEMBLES_PHYSICS as PHYSICS,
    GROUP_ENSEMBLES_PIKAN_MODELS as PIKAN_MODELS,
    LIU_COHORTS as COHORTS,
    TABLE71_BLENDS_NAMES as NAMES,
    WIDE_BLENDS_MODELS as BASE,
    WIDE_BLENDS_OUT as WIDE,
)


def is_pikan(weights):
    return bool(PIKAN_MODELS & set(weights))


def has_both_filters(weights):
    return set(FILTERS).issubset(weights)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def context(label):
    dataset, batch, group, nominal = COHORTS[NAMES.index(label)]
    development, test = cell_files(dataset, batch, group)
    assert set(development).isdisjoint(test)
    data, inputs = profiles(development, nominal, with_targets=True)
    fold, base = wide_training(label, data)
    return data, inputs["CatBoost_raw"][:, :17], fold, base, test, nominal


def fit_opt(model_class, dev, x, z, *, snapshots=OPT_SNAPSHOTS, transform=causal_scale, pair_indices=None,
            physics=PHYSICS, device="cuda"):
    usable = scoreable(dev)
    left, right = adjacent_pairs(dev, usable) if pair_indices is None else pair_indices
    assert len(left)
    if pair_indices is not None:
        usable[:] = False
        usable[np.r_[left, right]] = True
    train, validation = transform(x[usable], z)
    matrix = np.zeros_like(x)
    matrix[usable] = train
    y = dev.target.to_numpy(dtype=np.float32)[:, None]
    pairs = TensorDataset(*(torch.as_tensor(v, device=device) for v in
                            (matrix[left], matrix[right], y[left], y[right])))
    torch.manual_seed(42)
    rng = torch.Generator(device=device).manual_seed(420)
    model = model_class(SimpleNamespace(save_folder=None, log_dir=None, alpha=physics[0], beta=physics[1],
                                       warmup_epochs=8, warmup_lr=.0015, epochs=snapshots[-1],
                                       lr=.009, final_lr=.00025, lr_F=.001))
    forecasts = {}
    held = torch.from_numpy(validation).to(device)
    try:
        for epoch in range(1, snapshots[-1] + 1):
            fused_epoch(model, pairs, 1024 if len(left) > 1024 else 512, rng)
            model.scheduler.step()
            if epoch in snapshots:
                model.eval()
                with torch.inference_mode():
                    forecasts[epoch] = torch.cat([model.predict(part).ravel() for part in held.split(4096)]).cpu().numpy()
    finally:
        model.clear_logger()
    assert np.isfinite(np.stack(list(forecasts.values()))).all()
    return {str(epoch): values for epoch, values in forecasts.items()} | {
        "mean": np.mean(list(forecasts.values()), axis=0),
    }


def train_oof(label, model_class):
    data, x, fold, _, _, _ = context(label)
    folder = OUT / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "opt_oof_predictions.csv"
    if path.is_file():
        return
    assignment = data.cell.map(fold).to_numpy()
    estimates = {}
    for n in (1, 2, 3):
        held = assignment == n
        training = data.loc[~held].reset_index(drop=True)
        assert set(training.cell).isdisjoint(data.cell[held])
        forecasts = fit_opt(model_class, training, x[~held], x[held])
        for name, prediction in forecasts.items():
            estimates.setdefault(name, np.full(len(data), np.nan))[held] = prediction
        print(f"{label}: PIKAN Opt OOF {n}/3", flush=True)
    assert np.isfinite(np.column_stack(list(estimates.values()))).all()
    data.assign(fold=assignment, **estimates).to_csv(path, index=False)


def aligned(path, frame, fold):
    result = pd.read_csv(path)
    pd.testing.assert_frame_equal(frame[["cell", "cycle"]], result[["cell", "cycle"]], check_exact=True)
    pd.testing.assert_series_equal(frame.cell.map(fold), result.fold, check_names=False)
    np.testing.assert_array_equal(frame.target.to_numpy(dtype=np.float32), result.target.to_numpy(dtype=np.float32))
    return result


def candidate_predictions(label, data, fold, base, *, save_ranking=True):
    folder = MEDIUM / "causal" / label
    medium = aligned(folder / "author_oof_predictions.csv", data, fold)
    medium = {name: medium[name].to_numpy() for name in AUTHOR_GRID if name in medium}
    hyper = folder / "hyperparameter_oof_predictions.csv"
    if hyper.is_file():
        added = aligned(hyper, data, fold)
        medium.update({name: added[name].to_numpy() for name in AUTHOR_GRID if name in added})
    opt = aligned(OUT / label / "opt_oof_predictions.csv", data, fold)
    opt = {name: opt[name].to_numpy() for name in ("45", "60", "75", "mean")}
    eligible = scoreable(data)
    labeled = data.loc[eligible].reset_index(drop=True)
    pool = {name: base[name][eligible] for name in BASE}
    variants = {(kind, name, policy): apply_filter(data, y, policy)[eligible]
                for kind, forecasts in ((MED, medium), (OPT, opt))
                for name, y in forecasts.items() for policy in POLICIES}
    val = Validation(labeled, fold, {**pool, **variants})
    cost, rmse, mape, worst = val.costs(np.eye(len(pool) + len(variants)), 1)
    ranking = [dict(model=kind, configuration=name, filter=policy, validation_cost=cost[i],
                    validation_rmse=rmse[i], validation_mape=mape[i], worst_fold_ratio=worst[i])
               for i, (kind, name, policy) in enumerate(variants, len(pool))]
    ranking.sort(key=lambda row: (row["validation_cost"], row["validation_rmse"]))
    choices = {kind: next(row for row in ranking if row["model"] == kind) for kind in (MED, OPT)}
    if save_ranking:
        pd.DataFrame(ranking).to_csv(OUT / label / "pikan_validation_ranking.csv", index=False)
    for kind, row in choices.items():
        pool[kind] = variants[kind, row["configuration"], row["filter"]]
    return labeled, pool, choices


class EnsembleSearch:
    def __init__(self, validation, names):
        self.val = validation
        self.names = names
        self.recipes = {}

    def statistics(self, indices, weights):
        matrix = np.zeros((len(self.names), len(weights)))
        matrix[list(indices)] = np.asarray(weights).T / 100
        return np.column_stack(self.val.costs(matrix, len(indices)))

    def store(self, indices, weights, values, converged=None):
        assert (weights >= 1).all() and weights.sum() == 100
        composition = {self.names[i]: int(w) for i, w in zip(indices, weights, strict=True)}
        result = dict(model_set=" + ".join(composition), model_count=len(composition), weights_pct=composition,
                      validation_cost=float(values[0]), validation_rmse=float(values[1]),
                      validation_mape=float(values[2]), worst_fold_ratio=float(values[3]),
                      continuous_converged=converged)
        if indices not in self.recipes or self.rank(result) < self.rank(self.recipes[indices]):
            self.recipes[indices] = result

    @staticmethod
    def rank(row):
        return row["validation_cost"], row["validation_rmse"], row["model_set"]

    def pairs(self):
        val = self.val
        grid = np.arange(1, 100)
        for i, j in combinations(range(len(self.names)), 2):
            r, m = pair_errors(val.y, val.error[:, i] + val.y, val.error[:, j] + val.y, val.groups, grid / 100)
            rmse, mape = val.by_group @ r, val.by_group @ m
            ratio = np.maximum(rmse / val.rmse_scale[:, None], mape / val.mape_scale[:, None])
            worst = ratio[1:].max(axis=0)
            cost = .8 * ratio[0] + .2 * worst + .002
            k = int(np.argmin(cost))
            self.store((i, j), np.array([grid[k], 100 - grid[k]]), (cost[k], rmse[0, k], mape[0, k], worst[k]))

    def optimize(self, indices, existing):
        if indices in self.recipes:
            return
        uniform = round_simplex(np.ones(len(indices)) / len(indices))
        weights = np.array([existing.get(self.names[i], 1) for i in indices])
        weights[np.argmax(weights)] -= weights.sum() - 100
        continuous, converged = self.val.continuous(list(indices), weights / 100)
        options = np.stack([weights, uniform, round_simplex(continuous) if np.isfinite(continuous).all() else weights])
        scores = self.statistics(indices, options)
        best = int(np.argmin(scores[:, 0]))
        self.store(indices, options[best], scores[best], converged)

    def refine(self, indices):
        row = self.recipes[indices]
        weights = np.array(list(row["weights_pct"].values()))
        eye = np.eye(len(weights), dtype=int)
        moves = np.array([eye[i] - eye[j] for i in range(len(weights)) for j in range(len(weights)) if i != j])
        for step in (2, 1):
            while len(moves):
                probes = weights + step * moves
                probes = probes[(probes >= 1).all(axis=1)]
                if not len(probes):
                    break
                scores = self.statistics(indices, probes)
                best = int(np.argmin(scores[:, 0]))
                if scores[best, 0] >= self.recipes[indices]["validation_cost"] - 1e-10:
                    break
                weights = probes[best]
                self.store(indices, weights, scores[best], row["continuous_converged"])

    def register(self, weights):
        indices = tuple(i for i, name in enumerate(self.names) if name in weights)
        ordered = np.array([weights[self.names[i]] for i in indices])
        values = self.statistics(indices, [ordered])[0]
        self.store(indices, ordered, values)
        return dict(self.recipes[indices])

    def run(self, archived, *, additional_requirements=()):
        self.pairs()
        for old in archived:
            self.register(old["weights_pct"])
        requirements = (lambda w: True, is_pikan, lambda w: OPT in w, has_both_filters,
                        lambda w: is_pikan(w) and not (set(FILTERS) & set(w)),
                        *(lambda w, name=name: name in w for name in FILTERS), *additional_requirements)
        for size in range(2, 11):
            ranked = sorted((i for i in self.recipes if len(i) == size), key=lambda i: self.rank(self.recipes[i]))
            leaders = set()
            for required in requirements:
                viable = [i for i in ranked if required(self.recipes[i]["weights_pct"])]
                leaders.update(viable[:BEAM])
            for indices in sorted(leaders):
                if size >= 3:
                    self.refine(indices)
                if size < 10:
                    for i in range(len(self.names)):
                        if i not in indices:
                            addition = tuple(sorted((*indices, i)))
                            self.optimize(addition, self.recipes[indices]["weights_pct"])
        return sorted(self.recipes.values(), key=self.rank)


def select(label):
    folder = OUT / label
    if (OUT / "frozen_selections.json").exists() or (folder / "test_recipe_digest.txt").exists():
        raise ValueError(f"{label}: the recipe is already sealed for evaluation")
    data, _, fold, base, _, _ = context(label)
    labeled, predictions, choices = candidate_predictions(label, data, fold, base)
    names = tuple(predictions)
    search = EnsembleSearch(Validation(labeled, fold, predictions), names)
    prior = json.loads((WIDE / label / "wide_recipe_lock.json").read_text(encoding="utf-8"))
    anchors = pd.DataFrame(prior["subsets"]).drop_duplicates("model_count").to_dict("records")
    baseline = search.register(prior["subsets"][0]["weights_pct"])
    ranked = search.run(anchors)
    wide_rules = (("wide_pikan", is_pikan),
                  ("wide_opt", lambda w: OPT in w),
                  ("wide_recovery", lambda w: is_pikan(w) and FILTERS[0] in w and FILTERS[1] not in w),
                  ("wide_no_recovery", lambda w: is_pikan(w) and FILTERS[1] in w and FILTERS[0] not in w),
                  ("wide_both_filters", lambda w: is_pikan(w) and has_both_filters(w)),
                  ("wide_neither_filter", lambda w: is_pikan(w) and not (set(FILTERS) & set(w))))
    rules = [(name, lambda w, check=check: len(w) >= 5 and check(w)) for name, check in wide_rules]
    rules.append(("unrestricted", lambda w: True))
    recipes = [next(row for row in ranked if check(row["weights_pct"])) | {"recipe": name} for name, check in rules]
    recipes.extend(search.register({name: 100}) | {"recipe": name} for name in (MED, OPT))
    recipes.append(baseline | {"recipe": "previous_wide"})
    pd.DataFrame(ranked).to_csv(folder / "validation_ensembles.csv", index=False)
    source = MEDIUM / "causal" / label / "author_recipes_locked.json"
    write_json(folder / "selection.json",
               dict(label=label, development_cells=sorted(data.cell.unique()), folds=fold, candidate_names=names,
                    choices=choices, medium_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    prior_wide_sha256=hashlib.sha256((WIDE / label / "wide_recipe_lock.json").read_bytes()).hexdigest(),
                    opt=dict(epochs=OPT_SNAPSHOTS, alpha=PHYSICS[0], beta=PHYSICS[1], seed=42),
                    weight_step=.01, beam_width=BEAM, subsets_searched=len(ranked), subsets=recipes))
    print(f"{label}: {len(ranked)} OOF subsets, {recipes[0]['weights_pct']}", flush=True)


def freeze_all(root=OUT):
    manifest = root / "frozen_selections.json"
    paths = {name: root / name / "selection.json" for name in NAMES}
    if not all(path.is_file() for path in paths.values()):
        raise FileNotFoundError("Freeze all group selections before scoring the test sets.")
    current = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != current:
            raise ValueError("A group selection changed after freezing.")
    else:
        write_json(manifest, current)
    return current


def test(label, model_class, medium_class):
    folder = OUT / label
    lock = folder / "selection.json"
    payload = lock.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    marker = folder / "test_recipe_digest.txt"
    if marker.exists():
        assert marker.read_text(encoding="utf-8") == digest
        if (folder / "all_subset_metrics.csv").exists():
            return
    marker.write_text(digest, encoding="utf-8")
    selected = json.loads(payload)
    assert selected["opt"] == dict(epochs=list(OPT_SNAPSHOTS), alpha=PHYSICS[0], beta=PHYSICS[1], seed=42)
    data, x, fold, _, test_paths, nominal = context(label)
    assert selected["development_cells"] == sorted(data.cell.unique()) and selected["folds"] == fold
    test_rows, test_input = profiles(test_paths, nominal, with_targets=False)
    assert set(data.cell).isdisjoint(test_rows.cell)
    prior_wide = WIDE / label
    assert hashlib.sha256((prior_wide / "wide_recipe_lock.json").read_bytes()).hexdigest() == selected["prior_wide_sha256"]
    pd.testing.assert_frame_equal(test_rows, pd.read_csv(prior_wide / "test_rows_without_labels.csv"), check_exact=True)
    with np.load(prior_wide / "base_predictions_without_labels.npz", allow_pickle=False) as saved:
        assert tuple(saved["candidate_names"]) == BASE
        predictions = dict(zip(BASE, saved["base"].T, strict=True))
    opt = selected["choices"][OPT]
    z = test_input["CatBoost_raw"][:, :17]
    opt_scores = fit_opt(model_class, data, x, z)
    predictions[OPT] = apply_filter(test_rows, opt_scores[opt["configuration"]], opt["filter"])
    prior_medium = MEDIUM / "causal" / label
    payload_medium = (prior_medium / "author_recipes_locked.json").read_bytes()
    assert hashlib.sha256(payload_medium).hexdigest() == selected["medium_source_sha256"]
    assert (prior_medium / "test_recipe_digest.txt").read_text(encoding="utf-8") == selected["medium_source_sha256"]
    pd.testing.assert_frame_equal(test_rows, pd.read_csv(prior_medium / "test_rows_without_labels.csv"), check_exact=True)
    medium = selected["choices"][MED]
    medium_lock = json.loads(payload_medium)
    cfg = medium["configuration"]
    if medium["filter"] == medium_lock["filters"][cfg]:
        with np.load(prior_medium / "base_predictions_without_labels.npz", allow_pickle=False) as saved:
            names = saved["candidate_names"].tolist()
            predictions[MED] = saved["base"][:, names.index(cfg)]
    else:
        estimate = predict_author(medium_class, data, x, z, "causal", cfg, fused=cfg != PIKAN, fast_original=True)
        predictions[MED] = apply_filter(test_rows, estimate, medium["filter"])
    names = tuple(selected["candidate_names"])
    evaluate_forecasts(label, names, payload, test_rows, {name: predictions[name] for name in names}, test_paths, folder)


def report():
    rows = []
    frozen = freeze_all()
    for label in NAMES:
        folder = OUT / label
        payload = (folder / "selection.json").read_bytes()
        selection = json.loads(payload)
        digest = hashlib.sha256(payload).hexdigest()
        results = pd.read_csv(folder / "all_subset_metrics.csv")
        assert digest == frozen[label] and results.locked_sha256.eq(digest).all()
        assert list(results.recipe) == [row["recipe"] for row in selection["subsets"]]
        for row in results.itertuples():
            weights = json.loads(row.weights_pct)
            assert sum(weights.values()) == 100 and len(weights) == row.model_count
            if row.recipe.startswith("wide_"):
                assert 5 <= row.model_count <= 10 and bool({MED, OPT} & weights.keys())
        rows.append(results.assign(subsets_searched=selection["subsets_searched"]))
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(OUT / "all_selected_ensembles.csv", index=False)
    winners = table.loc[table.recipe.eq("wide_pikan")]
    winners.to_csv(OUT / "best_ensembles_by_group.csv", index=False)
    offline = archived_offline_ensembles()
    offline.to_csv(OUT / "offline_archive_by_group.csv", index=False)
    write_report(winners, table, offline)
    print(winners[["label", "weights_pct", "validation_rmse", "validation_mape", "author_rmse", "author_mape",
                   "table_rmse", "table_mape", "both_below_table", "full_rmse", "full_mape"]].round(5).to_string(index=False))


def archived_offline_ensembles():
    records = []
    for label in NAMES:
        folder = MEDIUM / "offline" / label
        payload = (folder / "author_recipes_locked.json").read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        assert digest == (folder / "test_recipe_digest.txt").read_text(encoding="utf-8")
        locked = json.loads(payload)
        prior = json.loads((WIDE / label / "wide_recipe_lock.json").read_text(encoding="utf-8"))
        wide = prior["subsets"][0]["weights_pct"]
        for index, row in enumerate(locked["subsets"]):
            weights = dict(row["weights_pct"])
            wide_weight = weights.pop("Wide5", 0)
            if wide_weight:
                for name, weight in wide.items():
                    weights[name] = round(weights.get(name, 0) + wide_weight * weight / 100, 2)
            if 5 <= len(weights) <= 10:
                assert np.isclose(sum(weights.values()), 100, rtol=0, atol=1e-7)
                evaluated = pd.read_csv(folder / "all_subset_metrics.csv").iloc[index]
                assert evaluated.locked_sha256 == digest and json.loads(evaluated.weights_pct) == row["weights_pct"]
                records.append(evaluated.to_dict() | dict(expanded_model_count=len(weights),
                                                          expanded_weights_pct=json.dumps(weights), source="archive_offline"))
                break
    assert [row["label"] for row in records] == list(NAMES)
    return pd.DataFrame(records)


def write_report(winners, all_results, offline):
    def pair(rmse, mape):
        return f"{rmse:.3f} / {mape:.3f}".replace(".", ",")

    def display_weights(row):
        return ", ".join(f"{name} {weight}%" for name, weight in json.loads(row.weights_pct).items())

    def article_wins(rows):
        return int((rows.author_rmse.lt(rows.table_rmse) & rows.author_mape.lt(rows.table_mape)).sum())

    opt = all_results.loc[all_results.recipe.eq("wide_opt")].set_index("label")
    opt_alone = all_results.loc[all_results.recipe.eq(OPT)]
    prior = all_results.loc[all_results.recipe.eq("previous_wide")].set_index("label")
    compared = winners.set_index("label")
    improved = (compared.author_rmse.lt(prior.author_rmse) & compared.author_mape.lt(prior.author_mape)).sum()
    lines = [
        "# Ансамбли SoH на группах таблицы 7.1",
        "",
        f"Ансамбли из 5–10 моделей с PIKAN ниже обоих минимумов статьи в **{article_wins(winners)} из 11** групп. "
        f"Для варианта с обязательным PIKAN Opt таких групп **{article_wins(opt)} из 11**, "
        f"у одиночного Opt — **{article_wins(opt_alone)} из 11**.",
        "",
        f"Прежний ансамбль был ниже обоих минимумов в {article_wins(prior)} группах. "
        f"После нового подбора обе метрики снизились относительно прежнего ансамбля в {improved} группах.",
        "",
        "Порядок метрик во всех столбцах — RMSE в п.п. SoH / MAPE в %. "
        "Минимумы статьи взяты отдельно по каждой метрике из всех строк соответствующей группы.",
        "",
        "| Группа | Валидация | Тест по расчёту статьи | Минимумы статьи | Тест на всех доступных циклах | Состав |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in winners.itertuples():
        lines.append(f"| {row.label} | {pair(row.validation_rmse, row.validation_mape)} | "
                     f"{pair(row.author_rmse, row.author_mape)} | {pair(row.table_rmse, row.table_mape)} | "
                     f"{pair(row.full_rmse, row.full_mape)} | {display_weights(row)} |")
    lines.extend([
        "",
        "## Контрольные варианты",
        "",
        "| Группа | Тест ансамбля с обязательным Opt | Вес Opt | Тест прежнего ансамбля |",
        "|---|---:|---:|---:|",
    ])
    for label in NAMES:
        o, p = opt.loc[label], prior.loc[label]
        lines.append(f"| {label} | {pair(o.author_rmse, o.author_mape)} | {json.loads(o.weights_pct)[OPT]}% | "
                     f"{pair(p.author_rmse, p.author_mape)} |")
    lines.extend([
        "",
        "## Ретроспективный режим",
        "",
        f"В прежнем офлайн-эксперименте **{article_wins(offline)} из 11** групп ниже обоих минимумов таблицы 7.1. "
        "Для отчёта взят первый вариант из 5–10 компонентов по зафиксированному валидационному порядку. "
        "Нормализация использует полную историю батареи, а центрированное сглаживание может использовать последующие циклы. "
        "Метрики этого режима применимы к ретроспективному анализу. Использовался PIKAN Medium.",
        "",
        "| Группа | Тест в офлайн-режиме |",
        "|---|---:|",
    ])
    for row in offline.itertuples():
        lines.append(f"| {row.label} | {pair(row.author_rmse, row.author_mape)} |")
    lines.extend([
        "",
        "## Методика",
        "",
        "- Для каждой группы использованы три валидационных разбиения по батареям внутри исходной обучающей части. "
        "Нормализация PIKAN Opt рассчитывается только на обучающих батареях. "
        "Используются признаки текущего и предшествующих циклов без центрированных фильтров.",
        "- PIKAN Opt переобучен с нуля с исходной архитектурой и физическими лоссами. "
        "Коэффициенты α и β зафиксированы на 0,001. "
        "Валидация выбирает снимок на 45-й, 60-й, 75-й эпохе или их среднее, а также фильтр выхода.",
        "- Веса неотрицательны с шагом 1 п.п., сумма весов равна 100%. "
        "Все пары проверены на полной сетке весов. Для 3–10 моделей использован направленный поиск "
        "по подмножествам и уточнение весов вокруг лучших решений.",
        "- Основная версия выбиралась по совместному критерию RMSE и MAPE с учётом худшего из трёх "
        "валидационных разбиений и небольшим штрафом за размер ансамбля. "
        "Составы и веса зафиксированы до расчёта тестовых метрик этого эксперимента.",
        "- Для сравнения с таблицей 7.1 воспроизведён авторский расчёт на тех же строках. "
        "В этой реализации MAPE делится на прогноз, а границы сегментов берутся из скачков целевого ряда. "
        "На всех доступных циклах рассчитано среднее по батареям со стандартным знаменателем MAPE.",
        "- Тот же тест уже анализировался в предыдущих экспериментах. "
        "Подтверждение результата требует новых батарей, которые ещё не участвовали в проверках.",
        "",
        "Сравнение версий с физическими фильтрами и без них находится в `all_selected_ensembles.csv`. "
        "В каждой папке группы сохранены валидационный поиск, итоговые веса и хеш зафиксированного состава.",
    ])
    (OUT / "group_ensembles_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("train", "select", "test", "report"), required=True)
    cli.add_argument("--groups", nargs="+", choices=NAMES, default=NAMES)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    medium_class = author_class() if args.stage == "test" else None
    model_class = None
    if args.stage in ("train", "test"):
        module = author_module()
        module.device = "cuda"
        model_class = module.PIKAN_opt
    if args.stage == "test":
        freeze_all()
    with threadpool_limits(limits=2):
        if args.stage == "report":
            report()
            return
        for label in args.groups:
            if args.stage == "train":
                train_oof(label, model_class)
            elif args.stage == "select":
                if not args.resume or not (OUT / label / "selection.json").exists():
                    select(label)
            else:
                test(label, model_class, medium_class)


if __name__ == "__main__":
    main()
