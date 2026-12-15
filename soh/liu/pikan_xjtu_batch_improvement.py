"""Compare SoH ensembles on six XJTU batches, holding out whole cells for validation."""

import argparse
import hashlib
from itertools import product
import json

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts, score_matrix
from soh.liu.pikan_author_honest_blends import offline_minmax, smooth, wide_training
from soh.liu.pikan_causal_blend_search import profiles, scoreable
from soh.liu.pikan_group_ensembles import EnsembleSearch, candidate_predictions, fit_opt, is_pikan, write_json
from soh.liu.pikan_table71 import cell_files
from soh.liu.pikan_validation_upgrade import exact_recipe, soft_age_scale, soft_predictions, stable_gain
from recharge_baseline.pikan_catboost import author_module
from soh.xjtu.xjtu_b1_cellwise_upgrade import poly_ridge
from soh.constants import (
    AUTHOR_HONEST_BLENDS_OUT as MEDIUM,
    CAUSAL_BLEND_SEARCH_POLICIES as POLICIES,
    LIU_COHORTS as COHORTS,
    LIU_OUT as TABLE,
    TABLE71_BLENDS_NAMES as NAMES,
    VALIDATION_UPGRADE_OUT as UPGRADE,
    VALIDATION_UPGRADE_SOFT_OPT as SOFT_OPT,
    XJTU_BATCH_IMPROVEMENT_CHANGE as CHANGE,
    XJTU_BATCH_IMPROVEMENT_CYCLE_ADAPTIVE as CYCLE_ADAPTIVE,
    XJTU_BATCH_IMPROVEMENT_GROUPS as GROUPS,
    XJTU_BATCH_IMPROVEMENT_NEW_OPT as NEW_OPT,
    XJTU_BATCH_IMPROVEMENT_OUT as OUT,
    XJTU_BATCH_IMPROVEMENT_SNAPSHOTS as SNAPSHOTS,
    XJTU_BATCH_IMPROVEMENT_TABULAR as TABULAR,
    XJTU_BATCH_IMPROVEMENT_TRACKS as TRACKS,
)


def dataset(label, *, test=False):
    meta = COHORTS[NAMES.index(label)]
    dataset, batch, group, nominal = meta
    development, held = cell_files(dataset, batch, group)
    assert set(development).isdisjoint(held)
    paths = held if test else development
    frame, views = profiles(paths, nominal, with_targets=not test)
    return frame, views, held


def available_folds(label, frame):
    lock_path = UPGRADE / label / "selection.json"
    prior = json.loads(lock_path.read_text(encoding="utf-8"))
    assert sorted(frame.cell.unique()) == prior["development_cells"]
    source = json.loads((TABLE / "group_ensembles" / label / "selection.json").read_text(encoding="utf-8"))
    fold = source["folds"]
    assert set(frame.cell) == fold.keys()
    return fold


def prefix_view(frame, raw):
    """Compute changes from the first eight observable rows as of each cycle."""
    result = np.empty_like(raw)
    for idx in frame.groupby("cell", sort=False).indices.values():
        signal = pd.DataFrame(raw[idx, :-1])
        first = signal.iloc[:8].expanding().median()
        base = first.iloc[np.minimum(np.arange(len(signal)), 7)].set_axis(signal.index)
        result[idx, :-1] = signal.ewm(span=9, adjust=False).mean().sub(base).to_numpy()
    result[:, -1] = raw[:, -1]
    return result


def identity_scale(train, held):
    return train, held


def pikan_view(frame, views, track):
    raw = views["CatBoost_raw"][:, :17]
    if track == "causal":
        return prefix_view(frame, raw), soft_age_scale
    return offline_minmax(frame, raw), identity_scale


def training_turn(label, model_class, tracks):
    frame, views, _ = dataset(label)
    fold = available_folds(label, frame)
    assignment = frame.cell.map(fold).to_numpy()
    for track in tracks:
        folder = OUT / track / label
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "pikan_oof.npz"
        if target.exists():
            continue
        x, scaler = pikan_view(frame, views, track)
        values = {snapshot: np.full(len(frame), np.nan) for snapshot in (*map(str, SNAPSHOTS), "mean")}
        for number in (1, 2, 3):
            held = assignment == number
            dev = frame.loc[~held].reset_index(drop=True)
            assert set(dev.cell).isdisjoint(frame.loc[held, "cell"])
            fits = fit_opt(model_class, dev, x[~held], x[held], snapshots=SNAPSHOTS, transform=scaler)
            for key, prediction in fits.items():
                values[key][held] = prediction
            print(f"{label} {track} PIKAN fold {number}/3", flush=True)
        assert all(np.isfinite(p).all() for p in values.values())
        np.savez_compressed(target, cells=frame.cell.to_numpy(dtype=str), cycles=frame.cycle, folds=assignment, **values)


def sensor_features(frame, views, track):
    raw = views["CatBoost_raw"][:, :17]
    core = [0, 1, 4, 5, 6, 8, 9, 12, 13]
    relative = prefix_view(frame, raw)[:, core]
    p = raw[:, core]
    charge = views["Ridge_charge"][:, :8]
    if track == "retrospective":
        normalized = offline_minmax(frame, raw)[:, [*core, 16]]
        return np.column_stack([normalized, p, relative, charge])
    return np.column_stack([p, relative, charge])


def tabular_learner(name):
    if name == "SensorRidge":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), poly_ridge(12.))
    if name == "SensorHistGB":
        return HistGradientBoostingRegressor(max_iter=270, max_leaf_nodes=17, min_samples_leaf=9,
                                             l2_regularization=.3, early_stopping=False, random_state=137)
    return CatBoostRegressor(iterations=500, depth=3 if name.endswith("shallow") else 5, learning_rate=.045,
                             l2_leaf_reg=4, verbose=False, allow_writing_files=False, random_seed=137, thread_count=2)


def tabular_predictions(frame, inputs, valid_inputs):
    usable = scoreable(frame)
    fit, y = inputs[usable], frame.target.to_numpy()[usable]
    return {name: tabular_learner(name).fit(fit, y).predict(valid_inputs).astype(float) for name in TABULAR}


def train_tabular(label, tracks):
    frame, views, _ = dataset(label)
    fold = available_folds(label, frame)
    assignment = frame.cell.map(fold).to_numpy()
    for track in tracks:
        folder = OUT / track / label
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / "tabular_oof.npz"
        if out.exists():
            continue
        x = sensor_features(frame, views, track)
        forecasts = {name: np.full(len(frame), np.nan) for name in TABULAR}
        for i in (1, 2, 3):
            held = assignment == i
            dev = frame.loc[~held].reset_index(drop=True)
            assert set(dev.cell).isdisjoint(frame.loc[held, "cell"])
            for name, y in tabular_predictions(dev, x[~held], x[held]).items():
                forecasts[name][held] = y
        assert all(np.isfinite(p).all() for p in forecasts.values())
        np.savez_compressed(out, cells=frame.cell.to_numpy(dtype=str), cycles=frame.cycle, folds=assignment, **forecasts)
        print(f"{label} {track}: OOF CatBoost/Ridge/HistGB", flush=True)


def predict_changes(train, x, held, z):
    """Estimate the initial SoH from sensors and learn subsequent within-cell change."""
    train_first = train.groupby("cell", sort=False).head(1).index.to_numpy()
    val_first = held.groupby("cell", sort=False).head(1).index.to_numpy()
    train_target = train.target.to_numpy()
    assert scoreable(train)[train_first].all()
    begin_train = pd.Series(train_target[train_first], index=train.cell.iloc[train_first])
    initial = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                            StandardScaler(), Ridge(alpha=12.))
    begin_val = pd.Series(initial.fit(x[train_first], begin_train.to_numpy()).predict(z[val_first]),
                          index=held.cell.iloc[val_first])
    start_train = train.cell.map(begin_train).to_numpy()
    start_val = held.cell.map(begin_val).to_numpy()
    eligible = scoreable(train)
    y = train_target[eligible] - start_train[eligible]
    regressors = {
        "ChangeRidge": make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), poly_ridge(15.)),
        "ChangeHistGB": tabular_learner("SensorHistGB"),
    }
    return {name: start_val + model.fit(x[eligible], y).predict(z) for name, model in regressors.items()}


def train_change(label, tracks):
    frame, views, _ = dataset(label)
    fold = available_folds(label, frame)
    assignment = frame.cell.map(fold).to_numpy()
    for track in tracks:
        folder = OUT / track / label
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / "change_oof.npz"
        if out.exists():
            continue
        x = sensor_features(frame, views, track)
        forecasts = {name: np.full(len(frame), np.nan) for name in CHANGE}
        for i in (1, 2, 3):
            held = assignment == i
            dev_train = frame.loc[~held].reset_index(drop=True)
            dev_val = frame.loc[held].reset_index(drop=True)
            for name, values in predict_changes(dev_train, x[~held], dev_val, x[held]).items():
                forecasts[name][held] = values
        assert all(np.isfinite(p).all() for p in forecasts.values())
        np.savez_compressed(out, cells=frame.cell.to_numpy(dtype=str), cycles=frame.cycle, folds=assignment, **forecasts)
        print(f"{label} {track}: OOF models for initial SoH and change", flush=True)


def read_cache(path, frame, fold):
    with np.load(path, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache["cells"], frame.cell.to_numpy(dtype=str))
        np.testing.assert_array_equal(cache["cycles"], frame.cycle.to_numpy())
        np.testing.assert_array_equal(cache["folds"], frame.cell.map(fold).to_numpy())
        return {name: cache[name] for name in cache.files if name not in {"cells", "cycles", "folds"}}


def old_candidates(label, track, frame, fold, keep):
    _, wide = wide_training(label, frame)
    if track == "causal":
        archive = UPGRADE / label
        prior = json.loads((archive / "selection.json").read_text(encoding="utf-8"))
        _, predictions, _ = candidate_predictions(label, frame, fold, wide, save_ranking=False)
        cfg = prior["soft_opt"]
        raw = soft_predictions(archive, frame, fold)[cfg["snapshot"]]
        predictions[SOFT_OPT] = smooth(frame, raw, cfg["filter"])[keep]
        possible = [row for row in prior["subsets"] if set(row["weights_pct"]).issubset(predictions)]
        control = next(row for row in possible if row["recipe"] == "guarded")
        return predictions, possible, control, archive

    archive = MEDIUM / "offline" / label
    prior = json.loads((archive / "author_recipes_locked.json").read_text(encoding="utf-8"))
    cols = ["cell", "cycle"]
    raw = pd.read_csv(archive / "author_oof_predictions.csv")
    pd.testing.assert_frame_equal(frame[cols], raw[cols], check_exact=True)
    pd.testing.assert_series_equal(frame.cell.map(fold), raw.fold, check_names=False)
    tuned = archive / "hyperparameter_oof_predictions.csv"
    if tuned.exists():
        extra = pd.read_csv(tuned)
        pd.testing.assert_frame_equal(raw[[*cols, "fold"]], extra[[*cols, "fold"]], check_exact=True)
        raw = raw.assign(**{name: extra[name] for name in prior["filters"] if name in extra})
    forecasts = {name: wide[name][keep] if name in wide else smooth(frame, raw[name].to_numpy(), prior["filters"][name])[keep]
                 for name in prior["candidate_names"]}
    choices = prior["subsets"]
    control = next(row for row in choices if row["model_count"] >= 2)
    anchors = sorted((row for row in choices if row["model_count"] >= 2),
                     key=lambda row: row["validation_cost"])[:12]
    return forecasts, anchors, control, archive


def weighted_forecast(predictions, weights):
    return sum(predictions[name] * (weight / 100) for name, weight in weights.items())


def scheduled_forecast(cycle, early, late, center, width):
    gate = np.clip(.5 + (cycle - center) / width, 0., 1.)
    return (1. - gate) * early + gate * late


def select_schedule(dev, fold, pool, recipes, scales):
    """Choose one gradual change of weights using only cross-fitted predictions."""
    weights = [row["weights_pct"] for row in recipes]
    unique = list({tuple(sorted(row.items())): row for row in weights}.values())
    estimates = [weighted_forecast(pool, row) for row in unique]
    cycles = dev.cycle.to_numpy(dtype=float)
    typical_length = float(dev.groupby("cell").cycle.max().median())
    width = max(8., .2 * typical_length)
    schedules = []
    predictions = {}
    for i, j, fraction in product(range(len(unique)), range(len(unique)), (.45, .65)):
        if i == j or len(set(unique[i]) | set(unique[j])) > 10:
            continue
        center = fraction * typical_length
        schedules.append(dict(early=unique[i], late=unique[j], center=center, width=width))
        predictions[len(schedules) - 1] = scheduled_forecast(cycles, estimates[i], estimates[j], center, width)
    if not predictions:
        return None, None, None
    val = Validation(dev, fold, predictions)
    val.rmse_scale, val.mape_scale = scales.rmse_scale, scales.mape_scale
    cost, rmse, mape, worst = val.costs(np.eye(len(predictions)), 6)
    best = int(np.argmin(cost))
    row = dict(model_set=CYCLE_ADAPTIVE, model_count=1, weights_pct={CYCLE_ADAPTIVE: 100},
               validation_cost=float(cost[best]), validation_rmse=float(rmse[best]),
               validation_mape=float(mape[best]), worst_fold_ratio=float(worst[best]))
    return schedules[best], row, predictions[best]


def select(label, track):
    folder = OUT / track / label
    lock = folder / "selection.json"
    if lock.exists() and "age_schedule" in json.loads(lock.read_text(encoding="utf-8")):
        return
    if (OUT / "frozen_selections.json").exists():
        raise ValueError("Validation choices are already frozen.")
    data, _, _ = dataset(label)
    fold = available_folds(label, data)
    keep = scoreable(data)
    dev = data.loc[keep].reset_index(drop=True)
    pool, archived, control, prior_path = old_candidates(label, track, data, fold, keep)
    raw_opt = read_cache(folder / "pikan_oof.npz", data, fold)
    raw_trees = read_cache(folder / "tabular_oof.npz", data, fold) | read_cache(folder / "change_oof.npz", data, fold)
    policies = POLICIES if track == "causal" else (*POLICIES, "center7", "center15")
    search_inputs = {(NEW_OPT, snapshot, policy): smooth(data, y, policy)[keep]
                     for snapshot, y in raw_opt.items() for policy in policies}
    search_inputs.update({(name, "", policy): smooth(data, y, policy)[keep]
                          for name, y in raw_trees.items() for policy in policies})
    val = Validation(dev, fold, {**pool, **search_inputs})
    cost, rmse, mape, _ = val.costs(np.eye(val.error.shape[1]), 1)
    choices = [
        dict(name=name, snapshot=snap, policy=policy, cost=float(cost[i]),
             rmse=float(rmse[i]), mape=float(mape[i]))
        for i, (name, snap, policy) in enumerate(search_inputs, len(pool))
    ]
    choices.sort(key=lambda x: (x["cost"], x["rmse"], x["name"], x["policy"]))
    pd.DataFrame(choices).to_csv(folder / "candidate_validation.csv", index=False)
    options = {}
    for row in choices:
        name = row["name"]
        if name not in options:
            options[name] = row
            pool[name] = search_inputs[name, row["snapshot"], row["policy"]]
    search = EnsembleSearch(Validation(dev, fold, pool), tuple(pool))

    def with_pikan(weights):
        return is_pikan(weights) or any(name.startswith(("Author_PIKAN", "PIKAN_Opt")) for name in weights)

    ranked = search.run([row for row in archived if row["model_count"] >= 2],
                        additional_requirements=(with_pikan, lambda w: NEW_OPT in w))
    incumbent = exact_recipe(search, control["weights_pct"])
    eligible = [row for row in ranked if with_pikan(row["weights_pct"])]
    winner = min([incumbent, *eligible], key=search.rank)
    wide = next(row for row in eligible if 5 <= row["model_count"] <= 10)
    best_new_opt = next(row for row in eligible if NEW_OPT in row["weights_pct"])
    change = stable_gain(dev, pool, incumbent, winner)
    guarded = winner if change < 0 else incumbent
    named = [(incumbent, "incumbent"), (winner, "best_validation"), (guarded, "guarded"),
             (wide, "wide_validation"), (best_new_opt, "with_new_opt"),
             (exact_recipe(search, {NEW_OPT: 100}), "new_pikan_only")]
    shortlist = [incumbent, winner, wide, best_new_opt, *eligible[:5]]
    schedule, adaptive, adaptive_pred = select_schedule(dev, fold, pool, shortlist, search.val)
    policy = guarded
    if schedule is not None:
        pool[CYCLE_ADAPTIVE] = adaptive_pred
        named.append((adaptive, "age_adaptive"))
        if search.rank(adaptive) < search.rank(guarded) and stable_gain(dev, pool, incumbent, adaptive) < 0:
            policy = adaptive
    named.append((policy, "guarded_policy"))
    write_json(lock, dict(label=label, track=track, cells=sorted(data.cell.unique()),
                          prior_folder=prior_path.relative_to(TABLE).as_posix(), choices=options,
                          candidate_names=tuple(pool), snapshots=SNAPSHOTS, subsets_searched=len(ranked),
                          age_schedule=schedule, paired_change_plus_se=change,
                          subsets=[row | {"recipe": name} for row, name in named]))
    print(f"{label} {track}: {len(ranked)} combinations, best {winner['weights_pct']}", flush=True)


def lock_digests():
    files = {f"{track}/{label}": OUT / track / label / "selection.json" for track in TRACKS for label in GROUPS}
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}


def seal():
    current = lock_digests()
    path = OUT / "frozen_selections.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != current:
            raise ValueError("Validation choices changed after sealing.")
    else:
        write_json(path, current)
    return current


def test(label, track, model_class):
    folder = OUT / track / label
    if (folder / "all_subset_metrics.csv").is_file():
        return
    payload = (folder / "selection.json").read_bytes()
    lock = json.loads(payload)
    data, train_views, test_paths = dataset(label)
    held, test_views, _ = dataset(label, test=True)
    assert lock["cells"] == sorted(data.cell.unique()) and set(data.cell).isdisjoint(held.cell)
    archive = TABLE / lock["prior_folder"].replace("\\", "/")
    pd.testing.assert_frame_equal(held, pd.read_csv(archive / "test_rows_without_labels.csv"), check_exact=True)
    with np.load(archive / "base_predictions_without_labels.npz", allow_pickle=False) as cache:
        predictions = dict(zip(cache["candidate_names"].tolist(), cache["base"].T, strict=True))
    x, scale = pikan_view(data, train_views, track)
    z, _ = pikan_view(held, test_views, track)
    cfg = lock["choices"][NEW_OPT]
    new = fit_opt(model_class, data, x, z, snapshots=SNAPSHOTS, transform=scale)
    predictions[NEW_OPT] = smooth(held, new[cfg["snapshot"]], cfg["policy"])
    train_features = sensor_features(data, train_views, track)
    test_features = sensor_features(held, test_views, track)
    new_tabular = tabular_predictions(data, train_features, test_features)
    new_tabular.update(predict_changes(data, train_features, held, test_features))
    for name, prediction in new_tabular.items():
        predictions[name] = smooth(held, prediction, lock["choices"][name]["policy"])
    if (schedule := lock["age_schedule"]) is not None:
        predictions[CYCLE_ADAPTIVE] = scheduled_forecast(
            held.cycle.to_numpy(dtype=float), weighted_forecast(predictions, schedule["early"]),
            weighted_forecast(predictions, schedule["late"]), schedule["center"], schedule["width"],
        )
    names = tuple(lock["candidate_names"])
    evaluate_forecasts(label, names, payload, held, {name: predictions[name] for name in names}, test_paths, folder)


def audit_previous_blends():
    rows = []
    for label in GROUPS:
        prior = UPGRADE / label
        scores = pd.read_csv(prior / "all_subset_metrics.csv").set_index("recipe")
        chosen = scores.loc["guarded"]
        weights = json.loads(chosen.weights_pct)
        held = pd.read_csv(prior / "test_rows_without_labels.csv")
        _, _, paths = dataset(label, test=True)
        held["target"] = (np.concatenate([pd.read_csv(p, usecols=["capacity"]).capacity for p in paths]) / 2).astype(np.float32)
        eligible = scoreable(held)
        with np.load(prior / "base_predictions_without_labels.npz", allow_pickle=False) as archive:
            bank = dict(zip(archive["candidate_names"].tolist(), archive["base"].T, strict=True))
        names = [name for name in weights if name.startswith("PIKAN_")]
        share = sum(weights[name] for name in names)
        pikan = sum(weights[name] * bank[name] for name in names) / share
        other = sum(w * bank[name] for name, w in weights.items() if name not in names) / (100 - share)
        reconstructed = share / 100 * pikan + (1 - share / 100) * other
        prediction = np.column_stack([reconstructed, pikan, other])[eligible]
        metrics = score_matrix("XJTU", held.loc[eligible].reset_index(drop=True), prediction, False)
        np.testing.assert_allclose(metrics[:, 0], [chosen.full_rmse, chosen.full_mape], atol=1e-9, rtol=0)
        y = held.target.to_numpy()[eligible]
        corr = np.corrcoef(pikan[eligible] - y, other[eligible] - y)[0, 1]
        rows.append(dict(label=label, pikan_weight_pct=share, pikan_only_rmse=metrics[0, 1],
                         others_only_rmse=metrics[0, 2], blend_rmse=metrics[0, 0], residual_correlation=corr))
    return pd.DataFrame(rows)


def report():
    digests = seal()
    results = []
    for track in TRACKS:
        for label in GROUPS:
            folder = OUT / track / label
            part = pd.read_csv(folder / "all_subset_metrics.csv")
            assert part.locked_sha256.eq(digests[f"{track}/{label}"]).all()
            assert part.recipe.is_unique
            results.append(part.assign(track=track))
    table = pd.concat(results, ignore_index=True)
    table.to_csv(OUT / "comparison.csv", index=False)
    audit = audit_previous_blends()
    audit.to_csv(OUT / "previous_blend_diagnostic.csv", index=False)
    prior = pd.read_csv(UPGRADE / "comparison.csv")
    prev = prior.loc[prior.recipe.eq("guarded") & prior.label.isin(GROUPS)].set_index("label")
    checkpoints = pd.read_csv(TABLE / "reproduction_audit" / "checkpoint_comparison.csv")
    checkpoints = checkpoints.loc[checkpoints.method.eq("released_opt_original_loader")].set_index("label")

    def pair(row, rmse, mape):
        return f"{getattr(row, rmse):.4f} / {getattr(row, mape):.4f}".replace(".", ",")

    lines = [
        "# Дополнительные эксперименты по всем батчам XJTU",
        "",
        "В ячейках приведены RMSE в п.п. SoH и MAPE в процентах. "
        "Сравнение с таблицей 7.1 рассчитано по правилам статьи на сопоставленных тестовых циклах.",
        "",
        "## Почему подмешивание PIKAN не устраняет разрыв",
        "",
        "| Батч | Доля PIKAN в прежнем ансамбле | RMSE только части PIKAN | RMSE остальных моделей | "
        "RMSE ансамбля | Корреляция остатков | Опубликованный Opt с авторским загрузчиком (RMSE / MAPE) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in audit.itertuples():
        ckpt = checkpoints.loc[row.label]
        line = (f"| {row.label} | {row.pikan_weight_pct}% | {row.pikan_only_rmse:.3f} | "
                f"{row.others_only_rmse:.3f} | {row.blend_rmse:.3f} | {row.residual_correlation:.2f} | "
                f"{pair(ckpt, 'rmse_pp', 'mape_pct')} |")
        lines.append(line.replace(".", ","))
    lines.extend([
        "",
        "RMSE частей ансамбля и корреляция рассчитаны на всех наблюдаемых тестовых циклах. "
        "Для авторского чекпойнта использованы сопоставленные строки и расчёт статьи. "
        "Доля PIKAN включает Medium и Opt, обученные в ReCharge. PhysicsKAN обучается с другой функцией потерь.",
    ])
    budget_path = OUT / "training_budget_diagnostic.csv"
    if budget_path.exists():
        budget = pd.read_csv(budget_path)
        parity = pd.read_csv(OUT / "native_training_step_check.csv")
        peak = parity.max_prediction_difference.max()
        lines.extend([
            "",
            "## Проверка шага обучения и размера мини-батча PIKAN",
            "",
            f"Максимальная разница прогнозов после одного шага авторского и нашего циклов была {peak:.2g} "
            "в долях SoH. В таблице ниже входы и случайное разбиение пар одинаковы для двух бюджетов. "
            "Коэффициенты α и β зафиксированы на 0,001, эпоха выбрана на валидации.",
            "",
            "| Батч | Бюджет обучения | Мини-батч | Шагов оптимизатора | Эпоха по валидации | Тест (RMSE / MAPE) |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for row in budget.itertuples():
            lines.append(f"| {row.label} | {row.budget} | {row.batch_size} | {row.updates} | {row.best_epoch} | "
                         f"{pair(row, 'author_rmse', 'author_mape')} |")
    grid_path = OUT / "published_grid_diagnostic.csv"
    if grid_path.exists():
        published = pd.read_csv(grid_path)
        fixed = published.loc[published.summary.eq("fixed_001_001")]
        lines.extend([
            "",
            "## Как влияет подбор физических коэффициентов в опубликованных результатах",
            "",
            "Сравниваются опубликованные средние по десяти запускам с фиксированными α = β = 0,001 "
            "и опубликованные итоговые веса на сопоставленных строках.",
            "",
            "| Батч | Фиксированные α = β = 0,001 | Опубликованный чекпойнт Opt |",
            "|---|---:|---:|",
        ])
        for row in fixed.itertuples():
            ckpt = checkpoints.loc[row.label]
            lines.append(f"| {row.label} | {pair(row, 'rmse_pp', 'mape_pct')} | "
                         f"{pair(ckpt, 'rmse_pp', 'mape_pct')} |")
        lines.extend([
            "",
            "Авторский скрипт перебирает 49 пар α и β. Лучшее сочетание для каждого прогона определяется "
            "по MAPE на тесте. Опубликованная сетка использовалась здесь для аудита, а новые ансамбли "
            "выбирались по валидации.",
            "",
            "[Авторский скрипт XJTU](https://github.com/USTC-AI4EEE/PIKAN/blob/"
            "c8087c41e2a31831f9f6518fb03858c38e711bee/main_our_models_optimize_XJTU.py#L120-L143) · "
            "[Средние для 49 сочетаний](https://github.com/USTC-AI4EEE/PIKAN/blob/"
            "c8087c41e2a31831f9f6518fb03858c38e711bee/processed_results/results_soh-estimation/"
            "PIKAN_opt/PIKAN_opt_XJTU_results_group_mean.xlsx)",
        ])
    for track, heading in (("causal", "Только текущие и прошлые циклы"),
                           ("retrospective", "Ретроспективная обработка полного ряда датчиков")):
        part = table.query("track == @track and recipe == 'best_validation'")
        assert list(part.label) == list(GROUPS)
        wins = int(part.both_below_table.sum())
        lines.extend([
            "",
            f"## {heading}",
            "",
            f"Обе метрики ниже минимумов статьи в {wins} из 6 батчей.",
            "",
            "| Батч | Новый ансамбль | Прежний ReCharge | Минимумы статьи | Тест на всех циклах |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in part.itertuples():
            lines.append(f"| {row.label} | {pair(row, 'author_rmse', 'author_mape')} | "
                         f"{pair(prev.loc[row.label], 'author_rmse', 'author_mape')} | "
                         f"{pair(row, 'table_rmse', 'table_mape')} | {pair(row, 'full_rmse', 'full_mape')} |")
        guarded = table.query("track == @track and recipe == 'guarded_policy'")
        lines.extend([
            "",
            "| Батч | С проверкой устойчивости (методика статьи) | На всех тестовых циклах |",
            "|---|---:|---:|",
        ])
        for row in guarded.itertuples():
            lines.append(f"| {row.label} | {pair(row, 'author_rmse', 'author_mape')} | "
                         f"{pair(row, 'full_rmse', 'full_mape')} |")
        standalone = table.query("track == @track and recipe == 'new_pikan_only'")
        lines.extend([
            "",
            "| Батч | Одиночный PIKAN Opt (методика статьи) | Ниже обоих неокруглённых минимумов |",
            "|---|---:|:---:|",
        ])
        for row in standalone.itertuples():
            mark = "Да" if row.both_below_workbook else "—"
            lines.append(f"| {row.label} | {pair(row, 'author_rmse', 'author_mape')} | {mark} |")
    lines.extend([
        "",
        "## Методика",
        "",
        "- Дополнительный PIKAN Opt обучался до 140 эпох. В первом режиме использованы изменения признаков "
        "относительно первых доступных циклов, во втором — нормализация по всей истории сигналов батареи.",
        "- Отдельные CatBoost, HistGB и Ridge обучены на признаках зарядки и изменениях датчиков. "
        "В двух дополнительных моделях отдельно оценивались исходный SoH и изменение SoH относительно него.",
        "- Выбор сглаживания, снимков модели и весов выполнен по трём разбиениям с исключением целых батарей. "
        "Составы зафиксированы по хешам до оценки этого раунда на тесте. Тот же тест был доступен в предыдущих опытах.",
        "- Переменные веса переходят от раннего к позднему составу ансамбля по номеру цикла. "
        "Вариант сравнивался по тем же валидационным предсказаниям и включался после проверки устойчивости.",
        "- Ретроспективный режим использует будущие сигналы батареи и подходит для анализа полной истории.",
    ])
    (OUT / "xjtu_batch_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cols = ["label", "track", "recipe", "validation_rmse", "author_rmse", "author_mape",
            "full_rmse", "full_mape", "both_below_table"]
    print(table.loc[table.recipe.isin(("incumbent", "best_validation", "guarded_policy")), cols].round(5).to_string(index=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("train", "tabular", "change", "select", "test", "report", "audit"), required=True)
    cli.add_argument("--groups", choices=GROUPS, nargs="+", default=GROUPS)
    cli.add_argument("--tracks", choices=TRACKS, nargs="+", default=TRACKS)
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.stage in {"train", "test"}:
        author = author_module()
        author.device = "cuda"
    with threadpool_limits(limits=2):
        if args.stage == "report":
            report()
        elif args.stage == "audit":
            OUT.mkdir(parents=True, exist_ok=True)
            audit = audit_previous_blends()
            audit.to_csv(OUT / "previous_blend_diagnostic.csv", index=False)
            print(audit.round(4).to_string(index=False), flush=True)
        else:
            if args.stage == "test":
                seal()
            for label in args.groups:
                if args.stage == "train":
                    training_turn(label, author.PIKAN_opt, args.tracks)
                elif args.stage == "tabular":
                    train_tabular(label, args.tracks)
                elif args.stage == "change":
                    train_change(label, args.tracks)
                else:
                    for track in args.tracks:
                        if args.stage == "select":
                            select(label, track)
                        else:
                            test(label, track, author.PIKAN_opt)


if __name__ == "__main__":
    main()
