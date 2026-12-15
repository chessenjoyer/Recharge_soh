"""Validate a smooth degradation prior on the XJTU battery-disjoint folds."""

import argparse
import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts
from recharge_baseline.pikan_catboost import author_module
from soh.liu.transfer_models import data_for, fit_small_opt, opt_features
from soh.liu.pikan_xjtu_transfer_physics import previous_oof, read_oof
from soh.liu.pikan_xjtu_batch_improvement import dataset, weighted_forecast
from soh.liu.pikan_causal_blend_search import scoreable
from soh.liu.pikan_author_honest_blends import smooth
from soh.liu.pikan_group_ensembles import write_json
from soh.liu.pikan_group_ensembles import EnsembleSearch
from soh.liu.pikan_validation_upgrade import exact_recipe
from soh.constants import (
    XJTU_BATCH_IMPROVEMENT_GROUPS as GROUPS,
    XJTU_SHAPE_SMOOTHING_RECIPES as RECIPES,
    XJTU_SHAPE_SMOOTHING_RESULTS as RESULTS,
    XJTU_SHAPE_SMOOTHING_SETTINGS as SETTINGS,
    XJTU_SHAPE_SMOOTHING_SOURCE as SOURCE,
    XJTU_TRANSFER_PHYSICS_LOCAL as LOCAL,
    XJTU_TRANSFER_PHYSICS_OPT as OPT,
    XJTU_TRANSFER_PHYSICS_OUT as OUT,
)


@lru_cache(maxsize=48)
def differences(size):
    first = diags([-1., 1.], [0, 1], shape=(size - 1, size), format="csc")
    second = diags([1., -2., 1.], [0, 1, 2], shape=(size - 2, size), format="csc")
    return first, (second.T @ second).tocsc()


def physical_smooth(frame, prediction, config):
    curvature, rise, cutoff = config
    estimates = np.asarray(prediction, dtype=float).copy()
    for ids in frame.groupby("cell", sort=False).indices.values():
        if len(ids) < 3:
            continue
        y = estimates[ids].copy()
        d1, bends = differences(len(ids))
        backbone = curvature * bends
        fitted = y
        for _ in range(9 if cutoff or rise else 1):
            weight = np.minimum(1, cutoff / np.maximum(np.abs(y - fitted), 1e-10)) if cutoff else np.ones(len(y))
            system = diags(weight, format="csc") + backbone
            if rise:
                active = diags(rise * (d1 @ fitted > 0), format="csc", dtype=float)
                system += d1.T @ active @ d1
            fitted = spsolve(system, weight * y)
        estimates[ids] = fitted
    return estimates


def transform(frame, base, configuration):
    estimates = base.copy()
    for name, opts in configuration.items():
        estimates[f"Shape_{name}"] = physical_smooth(frame, base[name], opts)
    return estimates


def oof(label, cohort, config):
    base, prior = previous_oof(label, "retrospective", cohort, all_rows=True)
    assert prior == config["previous_sha256"]
    for filename in ("pooled_oof.npz", "template_oof.npz"):
        for name, values in read_oof(SOURCE / label / filename, cohort).items():
            base[name] = smooth(cohort.frame, values, config["choices"][name]["policy"])
    opt = config["choices"][OPT]
    values = read_oof(SOURCE / label / "opt_oof.npz", cohort)[opt["key"]]
    base[OPT] = smooth(cohort.frame, values, opt["policy"])
    return {row["recipe"]: weighted_forecast(base, row["weights_pct"]) for row in config["subsets"]
            if row["recipe"] in RECIPES} | {LOCAL: base[LOCAL]}


def select(label, cohort, config, source_digest):
    frame, fold = cohort.frame, cohort.folds
    keep = scoreable(frame)
    dev = frame.loc[keep].reset_index(drop=True)
    base = oof(label, cohort, config)
    choices = {}
    variants = {(name, setting): physical_smooth(frame, y, setting)[keep]
                for name, y in base.items() for setting in SETTINGS}
    val = Validation(dev, fold, variants)
    ranking, _, _, _ = val.costs(np.eye(len(variants)), 1)
    for index in np.argsort(ranking):
        name, setting = tuple(variants)[index]
        choices.setdefault(name, setting)
    bank = {name: y[keep] for name, y in base.items()}
    bank.update({f"Shape_{name}": variants[name, setting] for name, setting in choices.items()})
    search = EnsembleSearch(Validation(dev, fold, bank), tuple(bank))
    solos = [exact_recipe(search, {name: 100}) for name in bank]
    candidates = search.run(solos)
    robust = min([*solos, *candidates], key=search.rank)
    results = [(name, exact_recipe(search, {name: 100})) for name in RECIPES]
    results += [("smooth_pikan", exact_recipe(search, {"Shape_tuned_pikan": 100})), ("new_shape_blend", robust)]
    folder = RESULTS / label
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "selection.json", dict(parent_sha256=source_digest, smoothing=choices,
                                                development_cells=sorted(frame.cell.unique()),
                                                subsets=[row | {"recipe": name} for name, row in results]))


def test(label, cohort, config, digest):
    folder = RESULTS / label
    payload = (folder / "selection.json").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == digest
    lock = json.loads(payload)
    assert lock["parent_sha256"] == hashlib.sha256((SOURCE / label / "selection.json").read_bytes()).hexdigest()
    held, _, paths = dataset(label, test=True)
    assert set(held.cell).isdisjoint(lock["development_cells"])
    pd.testing.assert_frame_equal(held, pd.read_csv(SOURCE / label / "test_rows_without_labels.csv"), check_exact=True)
    with np.load(SOURCE / label / "base_predictions_without_labels.npz", allow_pickle=False) as cache:
        source = dict(zip(cache["candidate_names"].tolist(), cache["base"].T, strict=True))
    base = {row["recipe"]: weighted_forecast(source, row["weights_pct"]) for row in config["subsets"]
            if row["recipe"] in RECIPES} | {LOCAL: source[LOCAL]}
    bank = transform(held, base, lock["smoothing"])
    evaluate_forecasts(label, tuple(bank), payload, held, bank, paths, folder)
    return pd.read_csv(folder / "all_subset_metrics.csv")


def run():
    cohorts = data_for(GROUPS)
    parent = {label: (SOURCE / label / "selection.json").read_bytes() for label in GROUPS}
    sources = {label: json.loads(blob) for label, blob in parent.items()}
    seal = RESULTS / "frozen_selections.json"
    if not seal.is_file():
        for label, ensemble in sources.items():
            select(label, cohorts[label], ensemble, hashlib.sha256(parent[label]).hexdigest())
        write_json(seal, {label: hashlib.sha256((RESULTS / label / "selection.json").read_bytes()).hexdigest()
                          for label in GROUPS})
    digests = json.loads(seal.read_text(encoding="utf-8"))
    parts = [test(label, cohorts[label], sources[label], digests[label]) for label in GROUPS]
    result = pd.concat(parts, ignore_index=True)
    result.to_csv(RESULTS / "comparison.csv", index=False)
    print(result[["label", "recipe", "author_rmse", "author_mape", "both_below_workbook"]]
          .round(5).to_string(index=False), flush=True)


def calibration_features(frame, views, forecast):
    signal = views["CatBoost_raw"]
    age = frame.cycle.div(frame.groupby("cell").cycle.transform("max").clip(lower=1))
    # Include the measured charge and charge duration in the CV phase.
    return np.column_stack([forecast, age, age ** 2, signal[:, 12:14]])


def calibrate(cohort, held, views, development, prediction):
    frame = cohort.frame
    keep = scoreable(frame)
    residual = frame.target.to_numpy(dtype=float)[keep] - development[keep]
    cells = frame.cell[keep].reset_index(drop=True)
    offset = pd.Series(residual).groupby(cells).median().median()
    counts = cells.groupby(cells).transform("size").to_numpy()
    x = calibration_features(frame, cohort.views, development)[keep]
    z = calibration_features(held, views, prediction)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x = imputer.fit_transform(x)
    z = imputer.transform(z)
    scale = StandardScaler().fit(x, sample_weight=1 / counts)
    correction = Ridge(alpha=4).fit(scale.transform(x), residual, sample_weight=1 / counts).predict(scale.transform(z))
    return prediction + np.clip(offset, -.006, .006), prediction + .7 * np.clip(correction, -.006, .006)


def residual_profile(cohort, held, views, development, prediction):
    knots = np.linspace(0, 1, 9)
    feature_ids = [0, 1, 4, 5, 12, 13]

    def lifetime(frame, indices):
        cycles = frame.cycle.to_numpy(dtype=float)[indices]
        return cycles / max(cycles.max(), 1.)

    def signature(views, ids):
        return pd.DataFrame(views["CatBoost_raw"][ids[:12]][:, feature_ids]).median().to_numpy()

    frame = cohort.frame
    residual = frame.target.to_numpy(dtype=float) - development
    keep = scoreable(frame)
    shapes = []
    signatures = []
    for ids in frame.groupby("cell", sort=False).indices.values():
        age = lifetime(frame, ids)
        valid = keep[ids]
        bounds = np.maximum(0, np.abs(age[valid, None] - knots) - .10)
        shape = [np.median(residual[ids[valid]][bounds[:, j] == 0]) if (bounds[:, j] == 0).any()
                 else np.interp(knots[j], age[valid], residual[ids[valid]]) for j in range(len(knots))]
        shapes.append(shape)
        signatures.append(signature(cohort.views, ids))
    shapes = np.asarray(shapes)
    signatures = np.asarray(signatures)
    center = np.nanmedian(signatures, axis=0)
    signatures = np.where(np.isfinite(signatures), signatures, center)
    scale = np.nanquantile(signatures, .75, axis=0) - np.nanquantile(signatures, .25, axis=0)
    scale = np.where(scale > 1e-8, scale, np.inf)
    pooled = np.median(shapes, axis=0)
    fixed, matched = prediction.copy(), prediction.copy()
    for ids in held.groupby("cell", sort=False).indices.values():
        age = lifetime(held, ids)
        target = signature(views, ids)
        target = np.where(np.isfinite(target), target, center)
        distance = np.mean(np.nan_to_num(np.abs(signatures - target) / scale), axis=1)
        proximity = 1 / (1 + distance) ** 2
        nearest = .5 * (pooled + np.average(shapes, axis=0, weights=proximity))
        fixed[ids] += .7 * np.clip(np.interp(age, knots, pooled), -.006, .006)
        matched[ids] += .7 * np.clip(np.interp(age, knots, nearest), -.006, .006)
    return fixed, matched


def run_calibration(*, profile=False):
    out = OUT / ("profile_calibration" if profile else "residual_calibration")
    kinds = ("age_profile", "sensor_profile") if profile else ("offset", "ridge")
    correction = residual_profile if profile else calibrate
    cohorts = data_for(GROUPS)
    checks = {}
    for label in GROUPS:
        path = SOURCE / label / "selection.json"
        controls = [dict(recipe=name, weights_pct={name: 100}) for name in RECIPES]
        for name in RECIPES:
            controls.extend(dict(recipe=f"{kind}_{name}", weights_pct={f"{kind}_{name}": 100})
                            for kind in kinds)
        folder = out / label
        folder.mkdir(parents=True, exist_ok=True)
        selection = folder / "selection.json"
        expected = dict(parent_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), subsets=controls,
                        ridge_alpha=4, ridge_shrink=.7, correction_clip=.006,
                        calibration="Fixed correction learned on OOF residuals with equal cell weights")
        if profile:
            expected = dict(parent_sha256=expected["parent_sha256"], subsets=controls, knots=9, window_radius=.10,
                            shrink=.7, correction_clip=.006, initial_cycles=12)
        if selection.is_file():
            assert json.loads(selection.read_text(encoding="utf-8")) == expected
        else:
            write_json(selection, expected)
        checks[label] = hashlib.sha256(selection.read_bytes()).hexdigest()
    manifest = out / "frozen_selections.json"
    if manifest.is_file():
        assert json.loads(manifest.read_text(encoding="utf-8")) == checks
    else:
        write_json(manifest, checks)
    parts = []
    for label, cohort in cohorts.items():
        folder = out / label
        payload = (folder / "selection.json").read_bytes()
        assert hashlib.sha256(payload).hexdigest() == checks[label]
        parent = (SOURCE / label / "selection.json").read_bytes()
        assert hashlib.sha256(parent).hexdigest() == json.loads(payload)["parent_sha256"]
        config = json.loads(parent)
        development = oof(label, cohort, config)
        held, views, paths = dataset(label, test=True)
        assert set(held.cell).isdisjoint(cohort.frame.cell)
        pd.testing.assert_frame_equal(held, pd.read_csv(SOURCE / label / "test_rows_without_labels.csv"), check_exact=True)
        with np.load(SOURCE / label / "base_predictions_without_labels.npz", allow_pickle=False) as saved:
            source = dict(zip(saved["candidate_names"].tolist(), saved["base"].T, strict=True))
        forecasts = {row["recipe"]: weighted_forecast(source, row["weights_pct"]) for row in config["subsets"]
                     if row["recipe"] in RECIPES}
        for name in RECIPES:
            updates = correction(cohort, held, views, development[name], forecasts[name])
            forecasts.update({f"{kind}_{name}": prediction for kind, prediction in zip(kinds, updates, strict=True)})
        evaluate_forecasts(label, tuple(forecasts), payload, held, forecasts, paths, folder)
        parts.append(pd.read_csv(folder / "all_subset_metrics.csv"))
    result = pd.concat(parts, ignore_index=True)
    result.to_csv(out / "comparison.csv", index=False)


def run_seed_ensemble():
    label = GROUPS[0]
    parent = (SOURCE / label / "selection.json").read_bytes()
    settings = json.loads(parent)["choices"][OPT]
    seeds = (42, 113, 271)
    folder = OUT / "b1_seed_ensemble" / label
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "selection.json"
    recipes = [dict(recipe=name, weights_pct={name: 100}) for name in ("validated_opt", "mean_of_three")]
    manifest = dict(parent_sha256=hashlib.sha256(parent).hexdigest(), subsets=recipes,
                    seeds=list(seeds), ensemble="Uniform weights", configuration=settings)
    if lock.is_file():
        assert json.loads(lock.read_text(encoding="utf-8")) == manifest
    else:
        write_json(lock, manifest)
    payload = lock.read_bytes()
    cohort = data_for([label])[label]
    held, views, paths = dataset(label, test=True)
    assert set(held.cell).isdisjoint(cohort.frame.cell)
    pd.testing.assert_frame_equal(held, pd.read_csv(SOURCE / label / "test_rows_without_labels.csv"), check_exact=True)
    with np.load(SOURCE / label / "base_predictions_without_labels.npz", allow_pickle=False) as cache:
        bank = dict(zip(cache["candidate_names"].tolist(), cache["base"].T, strict=True))
    cfg, snapshot = settings["key"].split(":")
    module = author_module()
    module.device = "cuda"
    x, z = opt_features(cohort.frame, cohort.views), opt_features(held, views)
    predictions = [bank[OPT]]
    for seed in seeds[1:]:
        cache = folder / f"seed_{seed}.npy"
        if cache.is_file():
            forecast = np.load(cache, allow_pickle=False)
        else:
            y = fit_small_opt(module.PIKAN_opt, cohort.frame, x, z, cfg, snapshot, seed=seed)[settings["key"]]
            forecast = smooth(held, y, settings["policy"])
            np.save(cache, forecast, allow_pickle=False)
        predictions.append(forecast)
        print(f"XJTU B1 PIKAN Opt seed {seed} complete", flush=True)
    estimates = {"validated_opt": bank[OPT], "mean_of_three": np.mean(predictions, axis=0)}
    evaluate_forecasts(label, tuple(estimates), payload, held, estimates, paths, folder)
    result = pd.read_csv(folder / "all_subset_metrics.csv")
    result.to_csv(folder.parent / "comparison.csv", index=False)
    print(result[["recipe", "author_rmse", "author_mape", "both_below_workbook"]].to_string(index=False), flush=True)


def run_mape_choice():
    label = GROUPS[0]
    source = SOURCE / label
    validation = pd.read_csv(source / "candidate_validation.csv")
    pikan = validation.loc[validation.name.eq(OPT)]
    limit = 1.03 * pikan.validation_rmse.min()
    selected = pikan.loc[pikan.validation_rmse.le(limit)].sort_values(["validation_mape", "validation_rmse"]).iloc[0]
    folder = OUT / "b1_mape_selection" / label
    folder.mkdir(parents=True, exist_ok=True)
    recipe = "mape_at_valid_rmse"
    lock = folder / "selection.json"
    protocol = dict(validation_rmse_limit=limit, selected=selected.to_dict(),
                    validation_source_sha256=hashlib.sha256((source / "candidate_validation.csv").read_bytes()).hexdigest(),
                    subsets=[dict(recipe=recipe, weights_pct={recipe: 100})])
    if lock.is_file():
        assert json.loads(lock.read_text(encoding="utf-8")) == protocol
    else:
        write_json(lock, protocol)
    payload = lock.read_bytes()
    cohort = data_for([label])[label]
    held, views, paths = dataset(label, test=True)
    assert set(held.cell).isdisjoint(cohort.frame.cell)
    pd.testing.assert_frame_equal(held, pd.read_csv(source / "test_rows_without_labels.csv"), check_exact=True)
    module = author_module()
    module.device = "cuda"
    cfg, snapshot = selected.key.split(":")
    raw = fit_small_opt(module.PIKAN_opt, cohort.frame, opt_features(cohort.frame, cohort.views),
                        opt_features(held, views), cfg, snapshot)[selected.key]
    predictions = {recipe: smooth(held, raw, selected.policy)}
    evaluate_forecasts(label, tuple(predictions), payload, held, predictions, paths, folder)
    result = pd.read_csv(folder / "all_subset_metrics.csv")
    result.to_csv(folder.parent / "comparison.csv", index=False)
    print(result[["recipe", "author_rmse", "author_mape", "both_below_workbook"]].to_string(index=False), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--calibrate", action="store_true")
    modes.add_argument("--profile-calibration", action="store_true")
    modes.add_argument("--seed-ensemble", action="store_true")
    modes.add_argument("--mape-choice", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.seed_ensemble:
            run_seed_ensemble()
        elif args.mape_choice:
            run_mape_choice()
        elif args.calibrate:
            run_calibration()
        elif args.profile_calibration:
            run_calibration(profile=True)
        else:
            run()


if __name__ == "__main__":
    main()
