"""Train one PIKAN Opt on XJTU batteries with comparable CC current."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import TensorDataset

from soh.liu.pikan_author_honest_blends import adjacent_pairs, fused_epoch
from soh.liu.pikan_group_ensembles import EnsembleSearch, write_json
from soh.liu.pikan_validation_upgrade import exact_recipe
from soh.liu.pikan_xjtu_shape_smoothing import oof, physical_smooth
from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts
from recharge_baseline.pikan_catboost import author_module
from soh.liu.transfer_models import data_for, opt_features
from soh.liu.pikan_xjtu_batch_improvement import dataset, weighted_forecast
from soh.liu.pikan_causal_blend_search import scoreable
from soh.constants import (
    XJTU_SHAPE_SMOOTHING_RECIPES as RECIPES,
    XJTU_SHAPE_SMOOTHING_SOURCE as SOURCE,
    XJTU_SHARED_CURRENT_FAMILY as FAMILY,
    XJTU_SHARED_CURRENT_RESULTS as RESULTS,
    XJTU_SHARED_CURRENT_SHARED as SHARED,
    XJTU_SHARED_CURRENT_SNAPSHOTS as SNAPSHOTS,
)


def train(model_class, frame, matrix, evaluation):
    left, right = adjacent_pairs(frame, scoreable(frame))
    cells = frame.cell.to_numpy()[left]
    kept = []
    for cell in np.unique(cells):
        available = np.flatnonzero(cells == cell)
        positions = np.linspace(0, len(available) - 1, min(220, len(available)), dtype=int)
        kept.extend(available[positions])
    left, right = left[kept], right[kept]
    target = frame.target.to_numpy(dtype=np.float32)[:, None]
    rows = TensorDataset(*(torch.as_tensor(a, device="cuda")
                           for a in (matrix[left], matrix[right], target[left], target[right])))
    torch.manual_seed(113)
    rng = torch.Generator(device="cuda").manual_seed(171)
    settings = SimpleNamespace(save_folder=None, log_dir=None, alpha=.015, beta=.15,
                               warmup_epochs=14, warmup_lr=.0015, epochs=SNAPSHOTS[-1],
                               lr=.009, final_lr=.00025, lr_F=.001)
    model = model_class(settings)
    z = torch.as_tensor(evaluation, dtype=torch.float32, device="cuda")
    predictions = {}
    try:
        for epoch in range(1, SNAPSHOTS[-1] + 1):
            fused_epoch(model, rows, 512, rng)
            model.scheduler.step()
            if epoch in SNAPSHOTS:
                model.eval()
                with torch.inference_mode():
                    y = torch.cat([model.predict(chunk).ravel() for chunk in z.split(4096)]).cpu().numpy()
                predictions[str(epoch)] = y
    finally:
        model.clear_logger()
    predictions["mean"] = np.mean(list(predictions.values()), axis=0)
    return predictions


def select(label, cohort, forecasts):
    source = (SOURCE / label / "selection.json").read_bytes()
    config = json.loads(source)
    frame = cohort.frame
    eligible = scoreable(frame)
    labeled = frame.loc[eligible].reset_index(drop=True)
    bank = {name: y[eligible] for name, y in oof(label, cohort, config).items()}
    policies = ((0, 0, 0), (512, 0, 0), (512, 120, .006))
    variants = {(name, policy): (physical_smooth(frame, y, policy) if policy[0] else y)[eligible]
                for name, y in forecasts.items() for policy in policies}
    ranking = Validation(labeled, cohort.folds, {**bank, **variants})
    costs = ranking.costs(np.eye(len(bank) + len(variants)), 1)[0]
    key = min(zip(variants, costs[len(bank):], strict=True), key=lambda row: row[1])[0]
    bank[SHARED] = variants[key]
    selection = EnsembleSearch(Validation(labeled, cohort.folds, bank), tuple(bank))
    solos = [exact_recipe(selection, {name: 100}) for name in bank]
    candidates = selection.run(solos)
    selected = min([*solos, *candidates], key=selection.rank)
    recipes = [(name, exact_recipe(selection, {name: 100})) for name in RECIPES]
    recipes.extend([("shared_pikan", exact_recipe(selection, {SHARED: 100})), ("validated_blend", selected)])
    folder = RESULTS / label
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "selection.json", dict(reference_sha256=hashlib.sha256(source).hexdigest(),
                  key=key, subsets=[row | {"recipe": recipe} for recipe, row in recipes]))


def run():
    cohorts = data_for(FAMILY)
    module = author_module()
    module.device = "cuda"
    frame = pd.concat([c.frame for c in cohorts.values()], ignore_index=True)
    matrix = np.concatenate([opt_features(c.frame, c.views) for c in cohorts.values()])
    fold = np.concatenate([c.frame.cell.map(c.folds).to_numpy() for c in cohorts.values()])
    test_names = {path.name for c in cohorts.values() for path in c.test_paths}
    assert test_names.isdisjoint(frame.cell.str.rsplit("/", n=1).str[-1])
    RESULTS.mkdir(parents=True, exist_ok=True)
    cache = RESULTS / "oof.npz"
    if not cache.is_file():
        predictions = {key: np.zeros(len(frame)) for key in (*map(str, SNAPSHOTS), "mean")}
        for number in (1, 2, 3):
            fit = fold != number
            train_frame = frame.loc[fit].reset_index(drop=True)
            assert set(train_frame.cell).isdisjoint(frame.loc[~fit, "cell"])
            for name, y in train(module.PIKAN_opt, train_frame, matrix[fit], matrix[~fit]).items():
                predictions[name][~fit] = y
            print(f"Shared-current PIKAN validation fold {number}/3", flush=True)
        assert all(np.isfinite(y).all() for y in predictions.values())
        np.savez_compressed(cache, cell=frame.cell.to_numpy(dtype=str), cycle=frame.cycle, fold=fold, **predictions)
    seal = RESULTS / "frozen_selections.json"
    if not seal.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["cell"], frame.cell.to_numpy(dtype=str))
            np.testing.assert_array_equal(saved["cycle"], frame.cycle)
            np.testing.assert_array_equal(saved["fold"], fold)
            offset = 0
            for label, c in cohorts.items():
                stop = offset + len(c.frame)
                select(label, c, {name: saved[name][offset:stop] for name in (*map(str, SNAPSHOTS), "mean")})
                offset = stop
        write_json(seal, {label: hashlib.sha256((RESULTS / label / "selection.json").read_bytes()).hexdigest()
                          for label in FAMILY})
    seal_hashes = json.loads(seal.read_text(encoding="utf-8"))
    held = {label: dataset(label, test=True) for label in FAMILY}
    x = np.concatenate([opt_features(rows, views) for rows, views, _ in held.values()])
    final = train(module.PIKAN_opt, frame, matrix, x)
    parts = []
    offset = 0
    for label, (rows, _, paths) in held.items():
        folder = RESULTS / label
        payload = (folder / "selection.json").read_bytes()
        assert seal_hashes[label] == hashlib.sha256(payload).hexdigest()
        lock = json.loads(payload)
        source = (SOURCE / label / "selection.json").read_bytes()
        assert lock["reference_sha256"] == hashlib.sha256(source).hexdigest()
        pd.testing.assert_frame_equal(rows, pd.read_csv(SOURCE / label / "test_rows_without_labels.csv"), check_exact=True)
        with np.load(SOURCE / label / "base_predictions_without_labels.npz", allow_pickle=False) as saved:
            bank = dict(zip(saved["candidate_names"].tolist(), saved["base"].T, strict=True))
        base = {row["recipe"]: weighted_forecast(bank, row["weights_pct"]) for row in json.loads(source)["subsets"]
                if row["recipe"] in RECIPES}
        base["PreviousOptStandalone"] = bank["PreviousOptStandalone"]
        key, policy = lock["key"]
        stop = offset + len(rows)
        sensor_forecast = final[key][offset:stop]
        base[SHARED] = physical_smooth(rows, sensor_forecast, policy) if policy[0] else sensor_forecast
        offset = stop
        evaluate_forecasts(label, tuple(base), payload, rows, base, paths, folder)
        parts.append(pd.read_csv(folder / "all_subset_metrics.csv"))
    pd.concat(parts, ignore_index=True).to_csv(RESULTS / "comparison.csv", index=False)


def main():
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()


if __name__ == "__main__":
    main()
