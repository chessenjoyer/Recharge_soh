"""Blend the full-profile ensemble with a separately refitted PIKAN."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.liu.pikan_all_blend_subsets import evaluate_forecasts, search, Validation
from soh.liu.pikan_author_honest_blends import smooth
from soh.liu.pikan_causal_blend_search import scoreable
from soh.liu.pikan_full_history import data_for, experiment_settings, report, seed_experiment
from soh.constants import (
    FULL_HISTORY_HYBRID_OUTPUT as OUTPUT,
    FULL_HISTORY_HYBRID_TABLE as TABLE,
    FULL_HISTORY_SEED_RECORD as SEED_RECORD,
    TABLE71_BLENDS_NAMES as NAMES,
)


def load_frozen(folder, dev):
    payload = (folder / "selection.json").read_bytes()
    lock = json.loads(payload)
    metrics = pd.read_csv(folder / "all_subset_metrics.csv", usecols=["locked_sha256"])
    assert metrics.locked_sha256.eq(hashlib.sha256(payload).hexdigest()).all()
    oof = pd.read_csv(folder / "oof_predictions.csv")
    keys = ["cell", "cycle"]
    pd.testing.assert_frame_equal(oof[keys], dev[keys])
    test = pd.read_csv(folder / "test_rows_without_labels.csv")
    with np.load(folder / "base_predictions_without_labels.npz", allow_pickle=False) as cache:
        bank = dict(zip(cache["candidate_names"].tolist(), cache["base"].T))
    return lock, oof, test, bank


def weighted_recipe(weights, bank):
    assert sum(weights.values()) == 100
    return sum(weight / 100 * bank[name] for name, weight in weights.items())


def prepared_bank(lock, dev, oof, keys):
    return {name: smooth(dev, oof[name].to_numpy(), lock["filters"][name]) for name in keys}


def run(label, refits, profiles, root):
    frame, _, folds, test_paths = data_for(label)
    refit, regular_oof, refit_test, refit_bank = load_frozen(refits / label, frame)
    profile, profile_oof, profile_test, profile_bank = load_frozen(profiles / label, frame)
    assert refit["folds"] == profile["folds"] == folds
    pd.testing.assert_frame_equal(refit_test, profile_test)
    selected_refit = next(recipe for recipe in refit["subsets"] if recipe["recipe"] == "selected")
    selected_profile = next(recipe for recipe in profile["subsets"] if recipe["recipe"] == "selected")
    pikan = min([recipe for recipe in refit["subsets"]
                 if recipe["recipe"].startswith("PIKAN_") or recipe["recipe"] in ("SmoothedMAPE", "RelativeHuber")],
                key=lambda recipe: recipe["validation_cost"])
    components = [("RefitEnsemble", selected_refit, refit, regular_oof, refit_bank),
                  ("ProfileEnsemble", selected_profile, profile, profile_oof, profile_bank),
                  ("PIKAN", pikan, refit, regular_oof, refit_bank)]
    oof = {}
    forecasts = {}
    for name, recipe, lock, cv, bank in components:
        weights = recipe["weights_pct"]
        oof[name] = weighted_recipe(weights, prepared_bank(lock, frame, cv, weights))
        forecasts[name] = weighted_recipe(weights, bank)
    keep = scoreable(frame)
    searcher = Validation(frame.loc[keep].reset_index(drop=True), folds,
                          {name: prediction[keep] for name, prediction in oof.items()})
    candidates = search(searcher, tuple(oof))
    ordered = sorted(candidates, key=lambda recipe: recipe["validation_cost"])
    best = ordered[0]
    best_pikan = next(recipe for recipe in ordered if "PIKAN" in recipe["weights_pct"])
    recipes = [{**best, "recipe": "selected"}, {**best_pikan, "recipe": "selected_with_pikan"}]
    recipes.extend({**recipe, "recipe": f"subset_{i}"} for i, recipe in enumerate(ordered, start=1))
    lock = dict(folds=folds, history="complete sensor profile per battery", test_targets_used_for_selection=False,
                subsets=recipes, filters=dict.fromkeys(oof, "none"), selected_from_oof=best["model_set"],
                pikan_variant=pikan["recipe"], seeds=SEED_RECORD,
                budget=experiment_settings(SimpleNamespace(pikan_epochs=0, neural_epochs=0, filter_epochs=0)))
    folder = root / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "selection.json"
    path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    pd.DataFrame(oof).assign(cell=frame.cell, cycle=frame.cycle).to_csv(folder / "oof_predictions.csv", index=False)
    evaluate_forecasts(label, tuple(forecasts), path.read_bytes(), refit_test, forecasts, test_paths, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=NAMES, required=True)
    parser.add_argument("--refits", type=Path, default=TABLE / "full_history_compact")
    parser.add_argument("--profiles", type=Path, default=TABLE / "full_history_profiles")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    cli = parser.parse_args()
    seed_experiment()
    with threadpool_limits(limits=2):
        for label in cli.groups:
            run(label, cli.refits, cli.profiles, cli.output)
    report(cli.output)


if __name__ == "__main__":
    main()
