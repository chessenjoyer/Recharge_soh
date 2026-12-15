"""Select five- to ten-model causal SoH ensembles from ten candidates."""

import argparse
import hashlib
import json
from math import comb

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts, search, verify_locks
from soh.liu.pikan_causal_blend_search import profiles, scoreable
from soh.liu.pikan_table71 import cell_files
from soh.liu.pikan_table71_blends import training_rows
from soh.liu.pikan_table71_filters import apply_filter
from soh.xjtu.xjtu_b1_gpu_upgrade import predict, train
from soh.xjtu.xjtu_rw_filter_blend_audit import result_folder
from soh.constants import (
    ALL_BLEND_SUBSETS_CANDIDATES as ORIGINAL,
    B1NetworkConfig as Config,
    CAUSAL_BLEND_SEARCH_POLICIES as POLICIES,
    LIU_COHORTS as COHORTS,
    TABLE71_BLENDS_NAMES as NAMES,
    WIDE_BLENDS_ADDED as ADDED,
    WIDE_BLENDS_COUNT as COUNT,
    WIDE_BLENDS_MAX_SIZE as MAX_SIZE,
    WIDE_BLENDS_MIN_SIZE as MIN_SIZE,
    WIDE_BLENDS_MODELS as MODELS,
    WIDE_BLENDS_OUT as OUT,
    WIDE_BLENDS_PHYSICAL_FILTERS as PHYSICAL_FILTERS,
    XJTU_RW_FILTER_BLEND_AUDIT_OUT as ARCHIVE,
)


def predict_added(name, dev, values, rows, test_values, *, device="cuda"):
    rows = training_rows(rows, 20_000 if name == "ExtraTrees_history" else 16_000)
    if name == "ExtraTrees_history":
        method = ExtraTreesRegressor(n_estimators=160, min_samples_leaf=3, max_features=.75, random_state=42, n_jobs=2)
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), method)
        return model.fit(values[rows], dev.target.to_numpy()[rows]).predict(test_values).astype(float)
    center = pd.DataFrame(values[rows]).median().fillna(0).to_numpy(dtype=np.float32)
    fit = np.where(np.isfinite(values), values, center)
    test = np.where(np.isfinite(test_values), test_values, center)
    device = torch.device(device)
    model, scale = train(Config("MLP", "causal_history", 0), 42, None, fit, dev, rows, device, epochs=95, batch_size=512)
    return predict(model, scale, test, device).astype(float)


def select(label):
    dataset, batch, group, nominal = COHORTS[NAMES.index(label)]
    paths, test_paths = cell_files(dataset, batch, group)
    assert set(paths).isdisjoint(test_paths)
    old_lock = (ARCHIVE / label / "all_subsets_locked.json").read_bytes()
    previous = json.loads(old_lock)
    control = json.loads((result_folder(label) / "frozen_recipes.json").read_text(encoding="utf-8"))
    archived = pd.read_csv(result_folder(label) / "validation_predictions.csv")
    dev, views = profiles(paths, nominal, with_targets=True)
    pd.testing.assert_frame_equal(archived[["cell", "cycle", "observable"]], dev[["cell", "cycle", "observable"]], check_exact=True)
    np.testing.assert_array_equal(archived.target.to_numpy(dtype=np.float32), dev.target.to_numpy())
    assert dev.cell.map(control["folds"]).equals(archived.fold)
    assert sorted(dev.cell.unique()) == control["training_cells"]
    usable = scoreable(dev)
    values = views["CatBoost_history"]
    extra = {name: np.full(len(dev), np.nan) for name in ADDED}
    for fold in (1, 2, 3):
        held = archived.fold.eq(fold).to_numpy()
        train_rows = np.flatnonzero(~held & usable)
        assert set(dev.cell.iloc[train_rows]).isdisjoint(dev.cell[held])
        for name in ADDED:
            extra[name][held] = predict_added(name, dev, values, train_rows, values[held])
        print(f"{label}: added models OOF fold {fold}/3", flush=True)
    assert all(np.isfinite(forecast).all() for forecast in extra.values())

    folder = OUT / label
    folder.mkdir(parents=True, exist_ok=True)
    dev.assign(fold=archived.fold, **extra).to_csv(folder / "added_oof_predictions.csv", index=False)
    filters = dict(previous["filters"])
    pool = {name: apply_filter(dev, archived[name].to_numpy(), filters[name])[usable] for name in ORIGINAL}
    extras = {(name, policy): apply_filter(dev, extra[name], policy)[usable] for name in ADDED for policy in POLICIES}
    labeled = dev.loc[usable].reset_index(drop=True)
    control_set = Validation(labeled, control["folds"], {**pool, **extras})
    cost, r, m, worst = control_set.costs(np.eye(len(pool) + len(extras)), 1)
    scores = pd.DataFrame([dict(model=name, filter=policy, validation_cost=cost[i], rmse=r[i], mape=m[i], worst_fold=worst[i])
                           for i, (name, policy) in enumerate(extras, start=len(pool))])
    scores = scores.sort_values(["validation_cost", "rmse", "filter"])
    scores.to_csv(folder / "added_filter_validation.csv", index=False)
    for row in scores.drop_duplicates("model").itertuples():
        filters[row.model] = row.filter
    pool.update({name: extras[name, filters[name]] for name in ADDED})
    selection = Validation(labeled, control["folds"], pool)
    recipes = search(selection, MODELS, min_models=MIN_SIZE, max_models=MAX_SIZE)
    recipes.sort(key=lambda row: (row["validation_cost"], row["validation_rmse"], row["model_set"]))
    assert len(recipes) == COUNT
    result = dict(label=label, filters=filters, validation_cells=control["training_cells"], candidate_names=MODELS,
                  prior_lock_sha256=hashlib.sha256(old_lock).hexdigest(), weight_step=.01, minimum_models=MIN_SIZE,
                  maximum_models=MAX_SIZE, test_labels_read=False, subsets=recipes)
    (folder / "wide_recipe_lock.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{label} selected {recipes[0]}", flush=True)


def test(label):
    dataset, batch, group, nominal = COHORTS[NAMES.index(label)]
    paths, test_paths = cell_files(dataset, batch, group)
    folder = OUT / label
    payload = (folder / "wide_recipe_lock.json").read_bytes()
    locked = json.loads(payload)
    prior_payload = (ARCHIVE / label / "all_subsets_locked.json").read_bytes()
    assert locked["prior_lock_sha256"] == hashlib.sha256(prior_payload).hexdigest()
    prior = json.loads(prior_payload)
    assert all(locked["filters"][name] == prior["filters"][name] for name in ORIGINAL)
    dev, x = profiles(paths, nominal, with_targets=True)
    held, z = profiles(test_paths, nominal, with_targets=False)
    assert sorted(dev.cell.unique()) == locked["validation_cells"]
    assert set(dev.cell).isdisjoint(held.cell)
    previous_rows = pd.read_csv(ARCHIVE / label / "test_rows_without_labels.csv")
    pd.testing.assert_frame_equal(held, previous_rows, check_exact=True)
    with np.load(ARCHIVE / label / "base_predictions_without_labels.npz", allow_pickle=False) as stored:
        assert tuple(stored["candidate_names"]) == ORIGINAL
        forecasts = dict(zip(ORIGINAL, stored["base"].T, strict=True))
    fit = np.flatnonzero(scoreable(dev))
    for name in ADDED:
        p = predict_added(name, dev, x["CatBoost_history"], fit, z["CatBoost_history"])
        forecasts[name] = apply_filter(held, p, locked["filters"][name])
    evaluate_forecasts(label, MODELS, payload, held, forecasts, test_paths, folder)


def lock_all():
    cohort = {}
    for label in NAMES:
        path = OUT / label / "wide_recipe_lock.json"
        cohort[label] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "all_wide_recipes_locked.json").write_text(json.dumps(cohort, indent=2), encoding="utf-8")


def verify_wide_locks():
    locked = json.loads((OUT / "all_wide_recipes_locked.json").read_text(encoding="utf-8"))
    assert tuple(locked) == NAMES
    for label, digest in locked.items():
        path = OUT / label / "wide_recipe_lock.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Recipe changed after lock: {label}")
    return locked


def report():
    manifest = verify_wide_locks()
    prior = pd.read_csv(ARCHIVE / "selected_by_validation.csv").set_index("label")
    data = []
    for label in NAMES:
        path = OUT / label
        frame = pd.read_csv(path / "all_subset_metrics.csv")
        assert len(frame) == frame.model_set.nunique() == COUNT
        assert frame.locked_sha256.eq(manifest[label]).all()
        assert frame.model_count.value_counts().to_dict() == {size: comb(len(MODELS), size) for size in range(MIN_SIZE, MAX_SIZE + 1)}
        for record, size in zip(frame.weights_pct, frame.model_count, strict=True):
            weights = json.loads(record)
            assert len(weights) == size and sum(weights.values()) == 100 and min(weights.values()) >= 1
        data.append(frame.assign(rank_oof=np.arange(1, COUNT + 1)))
    all_scores = pd.concat(data, ignore_index=True)
    winners = all_scores.loc[all_scores.rank_oof.eq(1)].copy()
    winners = winners.join(prior[["author_rmse", "author_mape"]].add_prefix("previous_"), on="label")
    winners["beats_previous"] = winners.author_rmse.lt(winners.previous_author_rmse) & winners.author_mape.lt(winners.previous_author_mape)
    chosen_weights = winners.weights_pct.map(json.loads)
    winners["largest_weight_pct"] = chosen_weights.map(lambda row: max(row.values()))
    winners["models_with_weight_at_least_5pct"] = chosen_weights.map(lambda row: sum(weight >= 5 for weight in row.values()))
    sizes = all_scores.drop_duplicates(["label", "model_count"])
    recovery, no_recovery = (all_scores.weights_pct.map(lambda text: name in json.loads(text)) for name in PHYSICAL_FILTERS)
    conditions = {"eligible_any": np.ones(len(all_scores), dtype=bool), "one_or_both": recovery | no_recovery,
                  "only_recovery": recovery & ~no_recovery, "only_no_recovery": no_recovery & ~recovery,
                  "both": recovery & no_recovery, "neither": ~recovery & ~no_recovery}
    comparison = pd.concat([all_scores.loc[mask].drop_duplicates("label").assign(filter_condition=mode)
                            for mode, mask in conditions.items()], ignore_index=True)
    all_scores.to_csv(OUT / "all_wide_metrics.csv", index=False)
    winners.to_csv(OUT / "wide_winners_by_group.csv", index=False)
    sizes.to_csv(OUT / "wide_winners_by_size.csv", index=False)
    comparison.to_csv(OUT / "wide_physical_filter_comparison.csv", index=False)
    cols = ["label", "model_count", "weights_pct", "author_rmse", "author_mape", "full_rmse", "full_mape", "both_below_table", "beats_previous"]
    print(winners[cols].round(5).to_string(index=False), flush=True)
    print("Solver states", all_scores.continuous_converged.value_counts(dropna=True).to_dict(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "seal", "test", "report"), required=True)
    parser.add_argument("--groups", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    source = json.loads((ARCHIVE / "global_lock.json").read_text(encoding="utf-8"))
    verify_locks(source)
    if args.stage in ("seal", "report"):
        (lock_all if args.stage == "seal" else report)()
    else:
        if args.stage == "test":
            verify_wide_locks()
        with threadpool_limits(limits=2):
            for label in args.groups:
                marker = "wide_recipe_lock.json" if args.stage == "select" else "all_subset_metrics.csv"
                if args.resume and (OUT / label / marker).exists():
                    continue
                (select if args.stage == "select" else test)(label)


if __name__ == "__main__":
    main()
