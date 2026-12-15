"""Validate full-profile regression and curve neighbors on the Table 7.1 split."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from soh.cycle_data import relative_age
from soh.liu.pikan_all_blend_subsets import evaluate_forecasts
from soh.liu.pikan_author_honest_blends import smooth
from soh.liu.pikan_causal_blend_search import scoreable
from soh.liu.pikan_full_history import data_for, freeze, read_profiles, report, seed_experiment, take
from soh.liu.pikan_table71_blends import training_rows
from soh.constants import (
    DEFAULT_SEED as SEED,
    FULL_HISTORY_PROFILES_CV_FIELDS as CV_FIELDS,
    FULL_HISTORY_PROFILES_ROOT as ROOT,
    TABLE71_BLENDS_NAMES as NAMES,
)


def profile_features(frame, values, fields=CV_FIELDS):
    features = np.zeros((len(frame), 3 + 4 * len(fields)), dtype=np.float32)
    for rows in frame.groupby("cell", sort=False).indices.values():
        x = pd.DataFrame(values[rows][:, fields]).replace([np.inf, -np.inf], np.nan)
        early = max(2, len(rows) // 10)
        summary = pd.concat([x.iloc[:early].median(), x.iloc[-early:].median(), x.quantile(.1), x.quantile(.9)])
        age = frame.cycle.to_numpy()[rows]
        progress = relative_age(age)
        features[rows] = np.column_stack([
            np.log1p(age), progress, np.full(len(rows), np.log1p(age[-1])),
            np.repeat(summary.fillna(0).to_numpy()[None, :], len(rows), axis=0)
        ])
    return features


def basis(z, only_age=False):
    age = z[:, [1]]
    powers = np.column_stack([age, age ** 2, age ** 3, np.maximum(age - .35, 0) ** 2,
                              np.maximum(age - .70, 0) ** 2])
    if only_age:
        return powers
    interactions = (powers[:, :, None] * z[:, None, 2:]).reshape(len(z), -1)
    return np.column_stack([powers, z[:, 2:], interactions])


def nearest_curves(train, held, profiles, queries, keep, k):
    indices = list(train.groupby("cell", sort=False).indices.values())
    signatures = profiles[[i[0] for i in indices], 2:]
    center = np.median(signatures, axis=0)
    spread = np.maximum(np.quantile(np.abs(signatures - center), .8, axis=0), 1e-5)
    y = train.target.to_numpy()
    output = np.empty(len(held))
    for rows in held.groupby("cell", sort=False).indices.values():
        distance = np.mean(np.minimum(np.abs(signatures - queries[rows[0], 2:]) / spread, 8.), axis=1)
        nearest = np.argsort(distance, kind="stable")[:k]
        weights, predictions = [], []
        for i in nearest:
            known = indices[i][keep[indices[i]]]
            if len(known) > 1:
                weights.append(1 / max(.1, distance[i]) ** 2)
                predictions.append(np.interp(queries[rows, 1], profiles[known, 1], y[known]))
        if not predictions:
            raise ValueError("No reference curve with targets")
        output[rows] = np.average(predictions, axis=0, weights=weights)
    return output


def fit(train_set, held_set):
    frame, x = train_set
    held, z = held_set
    assert "target" not in held and set(frame.cell).isdisjoint(held.cell)
    keep = scoreable(frame)
    rows = training_rows(np.flatnonzero(keep), 28_000)
    y = frame.target.to_numpy()
    context = profile_features(frame, x["CatBoost_raw"])
    query = profile_features(held, z["CatBoost_raw"])
    results = {}
    counts = frame.cell.map(frame.cell.value_counts()).to_numpy()
    for name, n_neighbors in (("ProfileCurveNeighbor1", 1), ("ProfileCurveNeighbor3", 3)):
        results[name] = nearest_curves(frame, held, context, query, keep, n_neighbors)
    for name, age_only, alpha in (("RelativeAgeSpline", True, .2), ("ProfileSplineRidge", False, 1.5)):
        a, b = basis(context[rows], age_only), basis(query, age_only)
        med, std = np.median(a, axis=0), np.maximum(np.std(a, axis=0), 1e-6)
        weights = 1 / counts[rows]
        results[name] = Ridge(alpha=alpha).fit((a - med) / std, y[rows], sample_weight=weights / weights.mean()).predict(
            (b - med) / std
        )
    current = np.column_stack([context, x["sensor_history"]])
    future = np.column_stack([query, z["sensor_history"]])
    for name, model in (
        ("ProfileCatBoost", CatBoostRegressor(iterations=360, depth=5, learning_rate=.055, random_seed=SEED,
                                            thread_count=3, allow_writing_files=False, verbose=False)),
        ("ProfileExtraTrees", ExtraTreesRegressor(n_estimators=120, min_samples_leaf=3, max_features=.7,
                                                random_state=SEED, n_jobs=3)),
    ):
        results[name] = model.fit(current[rows], y[rows]).predict(future)
    assert all(np.isfinite(value).all() for value in results.values())
    return results


def run(label, root):
    folder = root / label
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "all_subset_metrics.csv").is_file():
        return
    frame, views, folds, test_paths = data_for(label)
    oof = {}
    for fold in (1, 2, 3):
        held = frame.cell.map(folds).eq(fold).to_numpy()
        estimates = fit(take(frame, views, ~held), take(frame, views, held, False))
        for name, predictions in estimates.items():
            oof.setdefault(name, np.full(len(frame), np.nan))[held] = predictions
    locked = freeze(frame, folds, oof, SimpleNamespace(pikan_epochs=0, neural_epochs=0, filter_epochs=0))
    lock_file = folder / "selection.json"
    lock_file.write_text(json.dumps(locked, indent=2), encoding="utf-8")
    pd.DataFrame(oof).assign(cell=frame.cell, cycle=frame.cycle).to_csv(folder / "oof_predictions.csv", index=False)
    test, inputs = read_profiles(test_paths)
    forecasts = fit((frame, views), (test, inputs))
    bank = {model: smooth(test, forecasts[model], policy) for model, policy in locked["filters"].items()}
    evaluate_forecasts(label, tuple(bank), lock_file.read_bytes(), test, bank, test_paths, folder)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--groups", nargs="+", choices=NAMES, default=NAMES)
    cli.add_argument("--output", type=Path, default=ROOT)
    options = cli.parse_args()
    seed_experiment()
    with threadpool_limits(limits=2):
        for group in options.groups:
            run(group, options.output)
    report(options.output)


if __name__ == "__main__":
    main()
