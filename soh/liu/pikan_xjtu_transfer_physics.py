"""Run XJTU transfer training, validation, replay, and reporting."""

import argparse
import hashlib
import json

from scipy.optimize import lsq_linear
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
import torch

from recharge_baseline.pikan_catboost import author_module
from soh.constants import (
    CAUSAL_BLEND_SEARCH_CHARGE as CHARGE,
    CAUSAL_BLEND_SEARCH_POLICIES as POLICIES,
    XJTU_BATCH_IMPROVEMENT_CYCLE_ADAPTIVE as CYCLE_ADAPTIVE,
    XJTU_BATCH_IMPROVEMENT_GROUPS as GROUPS,
    XJTU_BATCH_IMPROVEMENT_NEW_OPT as NEW_OPT,
    XJTU_BATCH_IMPROVEMENT_OUT as PREVIOUS,
    XJTU_BATCH_IMPROVEMENT_TRACKS as TRACKS,
    XJTU_TRANSFER_PHYSICS_CV_MODELS as CV_MODELS,
    XJTU_TRANSFER_PHYSICS_LAST as LAST,
    XJTU_TRANSFER_PHYSICS_LOCAL as LOCAL,
    XJTU_TRANSFER_PHYSICS_OPT as OPT,
    XJTU_TRANSFER_PHYSICS_OUT as OUT,
    XJTU_TRANSFER_PHYSICS_POOLED as POOLED,
    XJTU_TRANSFER_PHYSICS_PRIOR as PRIOR,
    XJTU_TRANSFER_PHYSICS_TEMPLATES as TEMPLATES,
)
from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts
from soh.liu.pikan_author_honest_blends import smooth
from soh.liu.pikan_causal_blend_search import scoreable
from soh.liu.pikan_group_ensembles import EnsembleSearch, is_pikan, write_json
from soh.liu.pikan_validation_upgrade import exact_recipe, stable_gain
from soh.liu.pikan_xjtu_batch_improvement import (
    dataset,
    old_candidates,
    read_cache,
    scheduled_forecast,
    weighted_forecast,
)
from soh.liu.transfer_models import (
    Cohort,
    data_for,
    opt_features,
    fit_small_opt,
    save_oof,
    train_opt,
    transfer_features,
    sampled_rows,
    fit_change_transfer,
    fit_pooled,
)
from soh.liu.transfer_report import write_report


def combine_development(cohorts, track):
    frames = []
    matrices = []
    folds = []
    offsets = {}
    start = 0
    for label, cohort in cohorts.items():
        frames.append(cohort.frame)
        matrices.append(transfer_features(label, cohort.frame, cohort.views, track))
        folds.append(cohort.frame.cell.map(cohort.folds).to_numpy())
        offsets[label] = slice(start, start + len(cohort.frame))
        start += len(cohort.frame)
    panel = pd.concat(frames, ignore_index=True)
    held_cells = set(str(path.name) for c in cohorts.values() for path in c.test_paths)
    assert held_cells.isdisjoint(panel.cell.str.rsplit("/", n=1).str[-1])
    return panel, np.concatenate(matrices), np.concatenate(folds), offsets


def train_pooled(cohorts, track):
    root = OUT / track
    if all((root / label / "pooled_oof.npz").is_file() for label in cohorts):
        return
    panel, x, assignments, offsets = combine_development(cohorts, track)
    buffer = {name: np.full(len(panel), np.nan) for name in POOLED}
    for fold in (1, 2, 3):
        val = assignments == fold
        train = panel.loc[~val].reset_index(drop=True)
        held = panel.loc[val].drop(columns="target").reset_index(drop=True)
        for name, estimates in fit_pooled(train, x[~val], held, x[val]).items():
            buffer[name][val] = estimates
        print(f"{track}: transfer OOF fold {fold}/3 using {train.cell.nunique()} development cells", flush=True)
    for label, cohort in cohorts.items():
        dest = root / label
        dest.mkdir(parents=True, exist_ok=True)
        save_oof(dest / "pooled_oof.npz", cohort.frame, cohort.folds,
                 {name: estimates[offsets[label]] for name, estimates in buffer.items()})


def curve_signatures(frame, raw):
    """Represent a complete sensor profile at a fixed grid of relative cycle ages."""
    knots = (0., .15, .35, .55, .75, .9, 1.)
    for cell, rows in frame.groupby("cell", sort=False).indices.items():
        age = frame.cycle.to_numpy()[rows].astype(float)
        age_rel = age / max(1, age[-1])
        sensor = pd.DataFrame(raw[rows][:, [0, 1, 4, 5, 6, 8, 9, 12, 13]])
        values = sensor.rolling(9, center=True, min_periods=1).median().to_numpy()
        at_knots = np.array([np.interp(knots, age_rel, v) for v in values.T])
        first = at_knots[:, 0]
        signature = np.r_[np.log1p(age[-1]), first, (at_knots[:, 1:] - first[:, None]).ravel()]
        yield cell, rows, age_rel, signature


def aging_basis(age):
    return np.column_stack([
        np.ones_like(age),
        -np.expm1(-age / .10),
        -np.sqrt(age),
        -age,
        -np.square(np.maximum(0, age - .46)),
        -np.square(np.maximum(0, age - .7)),
    ])


def fit_curve(age, target):
    # Activation is bounded; degradation flows are nonnegative and add losses.
    design = aging_basis(age)
    regularizer = np.eye(design.shape[1]) * np.sqrt(max(.003, len(age) * .0001))
    regularizer[0, 0] = 0
    fit = lsq_linear(np.vstack([design, regularizer]), np.r_[target, np.zeros(design.shape[1])],
                     bounds=([.65, 0, 0, 0, 0, 0], [1.25, .14, .45, .45, 1.4, 2.6]))
    return fit.x


def find_templates(train, x, held, z):
    assert set(train.cell).isdisjoint(held.cell)
    examples = list(curve_signatures(train, x))
    sig = pd.DataFrame([signature for _, _, _, signature in examples])
    center = sig.median().fillna(0).to_numpy()
    spread = (sig.quantile(.9) - sig.quantile(.1)).to_numpy()
    spread = np.where(np.isfinite(spread) & (spread > 1e-8), spread, 1.)

    def scale(rows):
        return (np.where(np.isfinite(rows), rows, center) - center) / spread

    profile = scale(sig.to_numpy())
    known = scoreable(train)
    group = train.protocol.to_numpy()
    target = train.target.to_numpy()
    output = {name: np.full(len(held), np.nan) for name in TEMPLATES}
    families = np.array([group[ids[0]] for _, ids, _, _ in examples])
    coefficients = np.stack([fit_curve(rel[known[ids]], target[ids[known[ids]]]) for _, ids, rel, _ in examples])
    for _, rows, ages, signature in curve_signatures(held, z):
        distance = np.mean(np.square(profile - scale(signature)), axis=1)
        protocol = held.protocol.iloc[rows[0]]
        candidates = [np.interp(ages, rel[known[ids]], target[ids[known[ids]]])
                      for _, ids, rel, _ in examples]
        matrix = np.column_stack(candidates)
        for prefix, temp, penalty in (("Local", .12, np.inf), ("Shared", .24, .35)):
            penalties = np.where(families == protocol, 0., penalty)
            scores = (distance + penalties) / temp
            if not np.isfinite(scores).any():
                scores = distance / temp
            weights = np.exp(-(scores - scores.min()))
            weights /= weights.sum()
            output[prefix + "Curve"][rows] = matrix @ weights
            output[prefix + "ShapeCurve"][rows] = aging_basis(ages) @ (weights @ coefficients)
    return output


def combine_raw(cohorts):
    frame = pd.concat([c.frame.assign(protocol=label) for label, c in cohorts.items()], ignore_index=True)
    raw = np.concatenate([c.views["CatBoost_raw"][:, :16] for c in cohorts.values()])
    fold = np.concatenate([c.frame.cell.map(c.folds).to_numpy() for c in cohorts.values()])
    return frame, raw, fold


def train_templates(cohorts):
    root = OUT / "retrospective"
    if all((root / label / "template_oof.npz").is_file() for label in cohorts):
        with np.load(root / GROUPS[0] / "template_oof.npz", allow_pickle=False) as previous:
            if set(TEMPLATES).issubset(previous.files):
                return
    panel, raw, assignment = combine_raw(cohorts)
    results = {name: np.full(len(panel), np.nan) for name in TEMPLATES}
    for fold in (1, 2, 3):
        held = assignment == fold
        values = find_templates(panel.loc[~held].reset_index(drop=True), raw[~held],
                                panel.loc[held].drop(columns="target").reset_index(drop=True), raw[held])
        for name, prediction in values.items():
            results[name][held] = prediction
    for label, cohort in cohorts.items():
        folder = root / label
        folder.mkdir(parents=True, exist_ok=True)
        index = panel.protocol.eq(label)
        save_oof(folder / "template_oof.npz", cohort.frame, cohort.folds,
                 {name: values[index] for name, values in results.items()})
    print("Complete-profile neighbors: OOF predictions for six batches", flush=True)


def cache_pooled_test(cohorts, track):
    path = OUT / track / "pooled_test.npz"
    if path.is_file():
        return
    panel, input_x, _, _ = combine_development(cohorts, track)
    frames, inputs = [], []
    for label in cohorts:
        held, views, _ = dataset(label, test=True)
        frames.append(held)
        inputs.append(transfer_features(label, held, views, track))
    test = pd.concat(frames, ignore_index=True)
    assert set(panel.cell).isdisjoint(test.cell)
    test_input = np.concatenate(inputs)
    values = fit_pooled(panel, input_x, test, test_input)
    assert all(np.isfinite(p).all() for p in values.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, cell=test.cell.to_numpy(dtype=str), cycle=test.cycle.to_numpy(), **values)
    print(f"{track}: predicted all XJTU test batteries from pooled training", flush=True)


def cache_template_test(cohorts):
    path = OUT / "retrospective" / "templates_test.npz"
    if path.is_file():
        return
    panel, raw, _ = combine_raw(cohorts)
    frames, inputs = [], []
    for label in cohorts:
        held, views, _ = dataset(label, test=True)
        frames.append(held.assign(protocol=label))
        inputs.append(views["CatBoost_raw"][:, :16])
    held = pd.concat(frames, ignore_index=True)
    values = find_templates(panel, raw, held, np.concatenate(inputs))
    assert all(np.isfinite(p).all() for p in values.values())
    np.savez_compressed(path, cell=held.cell.to_numpy(dtype=str), cycle=held.cycle.to_numpy(), **values)


def read_test_cache(path, frame, models):
    with np.load(path, allow_pickle=False) as saved:
        keys = pd.MultiIndex.from_arrays((saved["cell"], saved["cycle"]))
        rows = keys.get_indexer(pd.MultiIndex.from_frame(frame[["cell", "cycle"]]))
        assert np.all(rows >= 0)
        return {name: saved[name][rows] for name in models}


def read_oof(path, cohort):
    frame = cohort.frame
    with np.load(path, allow_pickle=False) as source:
        np.testing.assert_array_equal(source["cell"], frame.cell.to_numpy(dtype=str))
        np.testing.assert_array_equal(source["cycle"], frame.cycle.to_numpy())
        np.testing.assert_array_equal(source["fold"], frame.cell.map(cohort.folds))
        return {name: source[name] for name in source.files if name not in {"cell", "cycle", "fold"}}


def old_recipes(lock):
    by_name = {row["recipe"]: row["weights_pct"] for row in lock["subsets"]}
    return {PRIOR: by_name["incumbent"], LAST: by_name["guarded_policy"], LOCAL: by_name["new_pikan_only"]}


def previous_oof(label, track, cohort, *, all_rows=False):
    frame, fold = cohort.frame, cohort.folds
    keep = np.ones(len(frame), dtype=bool) if all_rows else scoreable(frame)
    path = PREVIOUS / track / label
    payload = (path / "selection.json").read_bytes()
    prior_lock = json.loads(payload)
    bank, _, _, _ = old_candidates(label, track, frame, fold, keep)
    options = prior_lock["choices"]
    raw = {}
    for file in ("pikan_oof.npz", "tabular_oof.npz", "change_oof.npz"):
        raw.update(read_cache(path / file, frame, fold))
    for name, choice in options.items():
        key = choice["snapshot"] if name == NEW_OPT else name
        bank[name] = smooth(frame, raw[key], choice["policy"])[keep]
    schedule = prior_lock["age_schedule"]
    if schedule:
        bank[CYCLE_ADAPTIVE] = scheduled_forecast(
            frame.cycle.to_numpy(dtype=float)[keep], weighted_forecast(bank, schedule["early"]),
            weighted_forecast(bank, schedule["late"]), schedule["center"], schedule["width"],
        )
    prediction = {name: weighted_forecast(bank, weight) for name, weight in old_recipes(prior_lock).items()}
    # Assert each archived comparator is computed on exactly the same development rows.
    assert all(len(p) == int(keep.sum()) for p in prediction.values())
    return prediction, hashlib.sha256(payload).hexdigest()


def select(label, track, cohort, *, without_new_opt=False):
    cache = OUT / track / label
    root = OUT / "transfer_ablation" if without_new_opt else OUT / track
    folder = root / label
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "selection.json"
    if lock.is_file():
        return
    if (root / "frozen_selections.json").exists():
        raise ValueError("Validation choices are frozen.")
    frame = cohort.frame
    keep = scoreable(frame)
    dev = frame.loc[keep].reset_index(drop=True)
    bank, prior_digest = previous_oof(label, track, cohort)
    raw_pool = read_oof(cache / "pooled_oof.npz", cohort)
    if track == "retrospective":
        raw_pool.update(read_oof(cache / "template_oof.npz", cohort))
    policies = POLICIES if track == "causal" else (*POLICIES, "linear9", "center7", "center15", "center31")
    opt = read_oof(cache / "opt_oof.npz", cohort) if track == "retrospective" and not without_new_opt else {}
    variants = {(name, "", policy): smooth(frame, y, policy)[keep]
                for name, y in raw_pool.items() for policy in policies}
    variants.update({(OPT, key, policy): smooth(frame, y, policy)[keep]
                     for key, y in opt.items() for policy in policies})
    check = Validation(dev, cohort.folds, {**bank, **variants})
    cost, rmse, mape, _ = check.costs(np.eye(check.error.shape[1]), 1)
    ranking = [dict(name=name, key=key, policy=policy, validation_cost=float(cost[i]),
                    validation_rmse=float(rmse[i]), validation_mape=float(mape[i]))
               for i, (name, key, policy) in enumerate(variants, start=len(bank))]
    ranking.sort(key=lambda row: (row["validation_cost"], row["validation_rmse"], row["policy"]))
    pd.DataFrame(ranking).to_csv(folder / "candidate_validation.csv", index=False)
    chosen = {}
    for row in ranking:
        name = row["name"]
        if name not in chosen:
            chosen[name] = row
            bank[name] = variants[name, row["key"], row["policy"]]
    searcher = EnsembleSearch(Validation(dev, cohort.folds, bank), tuple(bank))
    old = exact_recipe(searcher, {PRIOR: 100})
    last = exact_recipe(searcher, {LAST: 100})
    solos = [exact_recipe(searcher, {name: 100}) for name in bank]

    def contains_physics(weights):
        return bool(set(weights) & {PRIOR, LAST, LOCAL, OPT}) or is_pikan(weights)

    rankings = searcher.run([], additional_requirements=(contains_physics,))
    feasible = [row for row in (*rankings, *solos) if contains_physics(row["weights_pct"])]
    best = min(feasible, key=searcher.rank)
    all_fits = sorted([old, last, *feasible], key=searcher.rank)
    guarded = old
    for candidate in all_fits[:15]:
        if (candidate["validation_rmse"] < old["validation_rmse"] and
                candidate["validation_mape"] < old["validation_mape"] and
                stable_gain(dev, bank, old, candidate) < 0):
            guarded = candidate
            break
    recipes = [(old, "incumbent"), (last, "previous_round"), (best, "best_validation"),
               (guarded, "guarded"), (min(solos, key=searcher.rank), "best_single")]
    if OPT in bank:
        recipes.append((exact_recipe(searcher, {OPT: 100}), "tuned_pikan"))
    write_json(lock, dict(label=label, track=track, development_cells=sorted(frame.cell.unique()),
                         previous_sha256=prior_digest, candidate_names=tuple(bank), choices=chosen,
                         considered_subsets=len(rankings),
                         subsets=[row | {"recipe": key} for row, key in recipes]))
    print(f"{track} {label}: best validated recipe {best['weights_pct']}", flush=True)


def seal(tracks=TRACKS):
    digests = {}
    for track in tracks:
        current = {f"{track}/{label}": hashlib.sha256((OUT / track / label / "selection.json").read_bytes()).hexdigest()
                   for label in GROUPS}
        path = OUT / track / "frozen_selections.json"
        if path.is_file():
            if json.loads(path.read_text(encoding="utf-8")) != current:
                raise ValueError(f"Selection has changed since {path} was written")
        else:
            write_json(path, current)
        digests.update(current)
    return digests


def test(label, track, cohort, cohorts, model_class, *, without_new_opt=False):
    folder = (OUT / "transfer_ablation" if without_new_opt else OUT / track) / label
    if (folder / "all_subset_metrics.csv").is_file():
        return
    payload = (folder / "selection.json").read_bytes()
    lock = json.loads(payload)
    assert lock["development_cells"] == sorted(cohort.frame.cell.unique())
    before = PREVIOUS / track / label
    previous_payload = (before / "selection.json").read_bytes()
    assert hashlib.sha256(previous_payload).hexdigest() == lock["previous_sha256"]
    held, views, test_paths = dataset(label, test=True)
    assert set(cohort.frame.cell).isdisjoint(held.cell)
    pd.testing.assert_frame_equal(held, pd.read_csv(before / "test_rows_without_labels.csv"), check_exact=True)
    with np.load(before / "base_predictions_without_labels.npz", allow_pickle=False) as cache:
        old_bank = dict(zip(cache["candidate_names"].tolist(), cache["base"].T, strict=True))
    predictions = {name: weighted_forecast(old_bank, weights)
                   for name, weights in old_recipes(json.loads(previous_payload)).items()}
    cache_pooled_test(cohorts, track)
    for name, y in read_test_cache(OUT / track / "pooled_test.npz", held, POOLED).items():
        predictions[name] = smooth(held, y, lock["choices"][name]["policy"])
    if OPT in lock["choices"]:
        cfg = lock["choices"][OPT]
        alpha_beta, snapshot = cfg["key"].split(":")
        trained = fit_small_opt(model_class, cohort.frame, opt_features(cohort.frame, cohort.views),
                                opt_features(held, views), alpha_beta, snapshot)
        predictions[OPT] = smooth(held, trained[cfg["key"]], cfg["policy"])
    if track == "retrospective":
        cache_template_test(cohorts)
        for name, y in read_test_cache(OUT / track / "templates_test.npz", held, TEMPLATES).items():
            predictions[name] = smooth(held, y, lock["choices"][name]["policy"])
    names = tuple(lock["candidate_names"])
    evaluate_forecasts(label, names, payload, held, {name: predictions[name] for name in names}, test_paths, folder)


def transfer_ablation(cohorts):
    root = OUT / "transfer_ablation"
    for label, data in cohorts.items():
        select(label, "retrospective", data, without_new_opt=True)
    manifest = {label: hashlib.sha256((root / label / "selection.json").read_bytes()).hexdigest() for label in GROUPS}
    lock = root / "frozen_selections.json"
    if lock.is_file():
        assert json.loads(lock.read_text(encoding="utf-8")) == manifest
    else:
        write_json(lock, manifest)
    for label, data in cohorts.items():
        test(label, "retrospective", data, cohorts, None, without_new_opt=True)
    parts = [pd.read_csv(root / label / "all_subset_metrics.csv") for label in GROUPS]
    for label, part in zip(GROUPS, parts, strict=True):
        assert part.locked_sha256.eq(manifest[label]).all()
    data = pd.concat(parts, ignore_index=True)
    data.to_csv(root / "comparison.csv", index=False)
    cols = ["label", "recipe", "author_rmse", "author_mape", "full_rmse", "full_mape", "both_below_workbook"]
    print(data[cols].round(5).to_string(index=False), flush=True)


def cv_phase_features(frame, views, track):
    raw = views["Ridge_charge"]
    columns = ("CV Q", "CV charge time", "charge_cv_share", "cv_charge_rate", "CC Q", "voltage std")
    values = pd.DataFrame(raw[:, [CHARGE.index(name) for name in columns]], columns=columns)
    by_cell = values.groupby(frame.cell, sort=False)
    short = by_cell.transform(lambda series: series.rolling(7, min_periods=1).median())
    first = by_cell.transform(lambda series: series.where(np.arange(len(series)) < 7).expanding().median())
    age = np.sqrt(frame.cycle.to_numpy(dtype=float))
    features = [age, *short.to_numpy().T, *(short - first).to_numpy().T, *first.to_numpy().T]
    signs = [-1, -1, -1, -1, 0, 0, 0, -1, -1, -1, 0, 0, 0, *([0] * len(columns))]
    if track == "retrospective":
        duration = frame.groupby("cell").cycle.transform("max").clip(lower=1)
        relative_phase = by_cell["CV Q"].transform(
            lambda series: (series - series.quantile(.10)) / max(series.quantile(.90) - series.quantile(.10), 1e-9)
        )
        features += [frame.cycle / duration, relative_phase]
        signs += [-1, -1]
    return np.column_stack(features), signs


def fit_cv_phase(train, x, held, signs):
    counts = train.groupby("cell").cycle.transform("size").to_numpy()
    weights = 1 / counts
    weights /= weights.mean()
    predictions = {}
    for name in CV_MODELS:
        model = HistGradientBoostingRegressor(max_iter=250, max_leaf_nodes=9, min_samples_leaf=14,
                                             learning_rate=.045, l2_regularization=.45,
                                             monotonic_cst=signs if name == "CVMonotone" else None,
                                             early_stopping=False, random_state=137)
        predictions[name] = model.fit(x, train.target, sample_weight=weights).predict(held)
    return predictions


def cv_phase_screen(cohorts, tracks):
    """Evaluate CV-phase priors and freeze decisions before loading test targets."""
    records = []
    out = OUT / "cv_phase"
    paths = [out / track / label / "selection.json" for track in tracks for label in GROUPS]
    seal_path = out / f"frozen_{'_'.join(tracks)}.json"
    if seal_path.is_file():
        verify_cv_phase(paths, seal_path, out)
        return
    for track in tracks:
        for label, cohort in cohorts.items():
            frame = cohort.frame
            keep = scoreable(frame)
            assignments = frame.cell.map(cohort.folds).to_numpy()
            cache = OUT / track / label / "cv_phase_development.npz"
            cache.parent.mkdir(parents=True, exist_ok=True)
            if cache.is_file():
                estimates = read_oof(cache, cohort)
            else:
                design, signs = cv_phase_features(frame, cohort.views, track)
                estimates = {name: np.full(len(frame), np.nan) for name in CV_MODELS}
                for number in (1, 2, 3):
                    valid = assignments == number
                    fit = (~valid) & keep
                    for name, value in fit_cv_phase(frame.loc[fit], design[fit], design[valid], signs).items():
                        estimates[name][valid] = value
                save_oof(cache, frame, cohort.folds, estimates)
            baseline, source = previous_oof(label, track, cohort)
            bank = {**baseline, **{name: values[keep] for name, values in estimates.items()}}
            selection = EnsembleSearch(Validation(frame.loc[keep].reset_index(drop=True), cohort.folds, bank), tuple(bank))
            old = exact_recipe(selection, {PRIOR: 100})
            last = exact_recipe(selection, {LAST: 100})
            has_cv = lambda weights: bool(set(weights) & estimates.keys())
            ranked = selection.run([old, last], additional_requirements=(has_cv,))
            reference = next(row for row in ranked if not has_cv(row["weights_pct"]))
            trials = [row for row in ranked if has_cv(row["weights_pct"]) and
                      row["validation_rmse"] < reference["validation_rmse"] and
                      row["validation_mape"] < reference["validation_mape"]]
            winner = min(trials, key=selection.rank) if trials else reference
            rows = [("incumbent", old), ("previous_round", last), ("same_bank_without_cv", reference)]
            rows.extend((name, exact_recipe(selection, {name: 100})) for name in estimates)
            rows.append(("new_blend", winner))
            subsets = [row | {"recipe": name} for name, row in rows]
            lock = out / track / label / "selection.json"
            lock.parent.mkdir(parents=True, exist_ok=True)
            write_json(lock, dict(development_cells=sorted(frame.cell.unique()), previous_sha256=source,
                                  subsets=subsets))
            records.extend(recipe | {"label": label, "track": track} for recipe in subsets)
    verify_cv_phase(paths, seal_path, out)
    result = pd.DataFrame(records)
    result.to_csv(OUT / "cv_phase_validation.csv", index=False)
    print(result[["track", "label", "recipe", "validation_rmse", "validation_mape", "weights_pct"]]
          .round(5).to_string(index=False), flush=True)


def verify_cv_phase(paths, seal_path, out):
    manifest = {path.relative_to(out).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    if seal_path.is_file():
        assert json.loads(seal_path.read_text(encoding="utf-8")) == manifest
    else:
        write_json(seal_path, manifest)
    return manifest


def cv_phase_test(cohorts, tracks):
    out = OUT / "cv_phase"
    paths = [out / track / label / "selection.json" for track in tracks for label in GROUPS]
    seal_path = out / f"frozen_{'_'.join(tracks)}.json"
    if not seal_path.is_file():
        raise ValueError("Select and freeze CV-phase choices before test.")
    manifest = verify_cv_phase(paths, seal_path, out)
    parts = []
    for track in tracks:
        for label, cohort in cohorts.items():
            folder = out / track / label
            payload = (folder / "selection.json").read_bytes()
            lock = json.loads(payload)
            before = PREVIOUS / track / label
            previous = (before / "selection.json").read_bytes()
            assert lock["previous_sha256"] == hashlib.sha256(previous).hexdigest()
            assert lock["development_cells"] == sorted(cohort.frame.cell.unique())
            held, views, paths = dataset(label, test=True)
            assert set(cohort.frame.cell).isdisjoint(held.cell)
            pd.testing.assert_frame_equal(held, pd.read_csv(before / "test_rows_without_labels.csv"), check_exact=True)
            with np.load(before / "base_predictions_without_labels.npz", allow_pickle=False) as saved:
                source = dict(zip(saved["candidate_names"].tolist(), saved["base"].T, strict=True))
            predictions = {name: weighted_forecast(source, weights)
                           for name, weights in old_recipes(json.loads(previous)).items()}
            keep = scoreable(cohort.frame)
            x, signs = cv_phase_features(cohort.frame, cohort.views, track)
            z, _ = cv_phase_features(held, views, track)
            predictions.update(fit_cv_phase(cohort.frame.loc[keep], x[keep], z, signs))
            evaluate_forecasts(label, tuple(predictions), payload, held, predictions, paths, folder)
            part = pd.read_csv(folder / "all_subset_metrics.csv")
            assert part.locked_sha256.eq(manifest[f"{track}/{label}/selection.json"]).all()
            parts.append(part.assign(track=track))
    pd.concat(parts, ignore_index=True).to_csv(out / "comparison.csv", index=False)


def report():
    write_report(seal())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("opt", "pooled", "templates", "forecast_cache", "ablation", "cv_phase", "cv_phase_test", "select", "test", "report"), required=True)
    parser.add_argument("--groups", choices=GROUPS, nargs="+", default=GROUPS)
    parser.add_argument("--tracks", choices=TRACKS, nargs="+", default=TRACKS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage in {"opt", "test"}:
        module = author_module()
        module.device = "cuda"
    with threadpool_limits(limits=2):
        if args.stage == "report":
            report()
            return
        cohorts = data_for(args.groups if args.stage == "opt" else GROUPS)
        if args.stage == "pooled":
            for track in args.tracks:
                train_pooled(cohorts, track)
            return
        if args.stage == "templates":
            train_templates(cohorts)
            return
        if args.stage == "forecast_cache":
            for track in args.tracks:
                cache_pooled_test(cohorts, track)
                if track == "retrospective":
                    cache_template_test(cohorts)
            return
        if args.stage == "ablation":
            transfer_ablation(cohorts)
            return
        if args.stage == "cv_phase":
            cv_phase_screen(cohorts, args.tracks)
            return
        if args.stage == "cv_phase_test":
            cv_phase_test(cohorts, args.tracks)
            return
        if args.stage == "test":
            seal(args.tracks)
        for label in args.groups:
            if args.stage == "opt":
                train_opt(label, cohorts[label], module.PIKAN_opt)
            elif args.stage == "select":
                for track in args.tracks:
                    select(label, track, cohorts[label])
            else:
                for track in args.tracks:
                    test(label, track, cohorts[label], cohorts, module.PIKAN_opt)


if __name__ == "__main__":
    main()
