"""Compare full-history smoothing and ensemble corrections against the saved ReCharge predictions."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts
from soh.liu.pikan_author_honest_blends import smooth
from soh.liu.pikan_causal_blend_search import scoreable
from soh.liu.pikan_full_history_hybrid import load_frozen, prepared_bank, weighted_recipe
from soh.liu.pikan_group_ensembles import candidate_predictions, context
from soh.liu.pikan_xjtu_shape_smoothing import physical_smooth
from soh.liu.pikan_xjtu_transfer_physics import previous_oof
from soh.constants import (
    HISTORY_GUARD_OUT as OUT,
    HISTORY_GUARD_POLICIES as POLICIES,
    HISTORY_GUARD_TARGETS as TARGETS,
    LIU_OUT as TABLE,
    XJTU_TRANSFER_PHYSICS_OUT as TRANSFER,
    XJTU_TRANSFER_PHYSICS_PRIOR as PRIOR,
)


@dataclass
class Cohort:
    frame: pd.DataFrame
    folds: dict


def cached_predictions(folder, recipe_name):
    lock = json.loads((folder / "selection.json").read_bytes())
    recipe = next(row for row in lock["subsets"] if row["recipe"] == recipe_name)
    with np.load(folder / "base_predictions_without_labels.npz", allow_pickle=False) as bundle:
        bank = dict(zip(bundle["candidate_names"].tolist(), bundle["base"].T, strict=True))
    test = pd.read_csv(folder / "test_rows_without_labels.csv")
    assert "target" not in test
    return recipe["weights_pct"], test, weighted_recipe(recipe["weights_pct"], bank)


def anchor(label):
    frame, _, folds, base, paths, _ = context(label)
    if label == "XJTU_B2":
        folder = TRANSFER / "causal" / label
        weights, test, fitted = cached_predictions(folder, "incumbent")
        assert weights == {PRIOR: 100}
        bank, _ = previous_oof(label, "causal", Cohort(frame, folds), all_rows=True)
        return frame, folds, paths, test, bank[PRIOR], fitted
    folder = TABLE / "validation_upgrade" / label
    weights, test, fitted = cached_predictions(folder, "guarded")
    _, bank, _ = candidate_predictions(label, frame, folds, base, save_ranking=False)
    keep = scoreable(frame)
    estimates = np.full(len(frame), np.nan)
    estimates[keep] = weighted_recipe(weights, bank)
    series = pd.Series(estimates)
    clean = series.groupby(frame.cell, sort=False).transform(lambda rows: rows.interpolate(limit_direction="both"))
    return frame, folds, paths, test, clean.to_numpy(dtype=float), fitted


def transform(frame, forecast, challenger):
    result = {}
    for name, config in POLICIES.items():
        adjusted = smooth(frame, forecast, config[0]) if len(config) == 1 else physical_smooth(frame, forecast, config)
        for fraction in (.25, .5, 1.):
            result[f"{name}_{fraction:g}"] = forecast + fraction * (adjusted - forecast)
    adjusted = smooth(frame, forecast, "center15")
    for fraction in (.025, .05, .10, .15, .20, .35):
        result[f"profile_{fraction:g}"] = (1 - fraction) * adjusted + fraction * challenger
    return result


def profile(label, dev, test):
    source = TABLE / "full_history_profiles" / label
    locked, raw, held, predictions = load_frozen(source, dev)
    pd.testing.assert_frame_equal(held, test)
    recipe = next(row for row in locked["subsets"] if row["recipe"] == "selected")["weights_pct"]
    return weighted_recipe(recipe, prepared_bank(locked, dev, raw, recipe)), weighted_recipe(recipe, predictions)


def run(label, root):
    frame, folds, paths, test, dev_anchor, test_anchor = anchor(label)
    assert np.isfinite(dev_anchor).all() and np.isfinite(test_anchor).all()
    dev_profile, test_profile = profile(label, frame, test)
    keep = scoreable(frame)
    # Combine the pooled error ratio with the worst fold. A ratio of 1 matches the baseline.
    oof = {"anchor": dev_anchor, **transform(frame, dev_anchor, dev_profile)}
    names = tuple(oof)
    judge = Validation(frame.loc[keep].reset_index(drop=True), folds, {name: p[keep] for name, p in oof.items()})
    rmse, mape = judge.errors(np.eye(len(oof)))
    ratios = np.maximum(rmse / rmse[:, [0]], mape / mape[:, [0]])
    cost = .8 * ratios[0] + .2 * ratios[1:].max(axis=0)
    eligible = np.flatnonzero((rmse[0] <= rmse[0, 0]) & (mape[0] <= mape[0, 0]))
    choices = eligible[eligible > 0]
    picked = int(choices[np.argmin(cost[choices])]) if len(choices) else int(np.argmin(cost[1:]) + 1)
    smooth_only = [i for i in range(1, len(names)) if not names[i].startswith("profile_")]
    safe_choices = [i for i in smooth_only if i in eligible] or smooth_only
    guarded = min(safe_choices, key=lambda i: cost[i])
    records = [
        dict(recipe=name, weights_pct={name: 100}, validation_rmse=float(rmse[0, i]),
             validation_mape=float(mape[0, i]), validation_cost=float(cost[i]))
        for i, name in enumerate(names)
    ]
    folder = root / label
    folder.mkdir(parents=True, exist_ok=True)
    lock = dict(label=label, folds=folds, test_targets_used_for_selection=False, selected=names[picked],
                guard_policy_chosen_after_exploration=True, selected_smoothing=names[guarded],
                subsets=[dict(records[picked], recipe="selected"),
                         dict(records[guarded], recipe="selected_smoothing"), *records])
    payload = json.dumps(lock, indent=2).encode()
    (folder / "selection.json").write_bytes(payload)
    fitted = {"anchor": test_anchor, **transform(test, test_anchor, test_profile)}
    evaluate_forecasts(label, names, payload, test, fitted, paths, folder)
    print(f"{label}: selected {names[picked]} on OOF; {len(choices)} full-history candidates improve both OOF errors")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--groups", nargs="+", choices=TARGETS, default=TARGETS)
    cli.add_argument("--output", type=Path, default=OUT)
    args = cli.parse_args()
    with threadpool_limits(limits=2):
        for group in args.groups:
            run(group, args.output)


if __name__ == "__main__":
    main()
