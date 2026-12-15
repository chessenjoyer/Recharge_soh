"""Refit weights for the four oversized Liu ensembles, using OOF predictions."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts, round_simplex
from soh.liu.pikan_author_honest_blends import smooth
from soh.liu.pikan_causal_blend_search import scoreable
from soh.liu.pikan_full_history_hybrid import load_frozen, prepared_bank
from soh.liu.pikan_group_ensembles import context
from soh.liu.pikan_xjtu_batch_improvement import dataset, old_candidates
from soh.liu.pikan_xjtu_shape_smoothing import physical_smooth, residual_profile
from soh.liu.pikan_xjtu_transfer_physics import read_oof
from soh.constants import (
    PROCESSED_RESULTS,
    COMPACT_ENSEMBLES_CAUSAL_PIKAN as CAUSAL_PIKAN,
    COMPACT_ENSEMBLES_COMMON as COMMON,
    COMPACT_ENSEMBLES_GROUPS as GROUPS,
    COMPACT_ENSEMBLES_OFFLINE as OFFLINE,
    COMPACT_ENSEMBLES_SMOOTHER as SMOOTHER,
    COMPACT_ENSEMBLES_TRANSFER_MODELS as TRANSFER_MODELS,
    LIU_OUT as TABLE,
    MAX_ENSEMBLE_MODELS as MAX_MODELS,
    XJTU_BATCH_IMPROVEMENT_OUT as BATCH,
    XJTU_TRANSFER_PHYSICS_OUT as TRANSFER,
)


def test_bank(folder, expected):
    actual = pd.read_csv(folder / "test_rows_without_labels.csv")
    pd.testing.assert_frame_equal(actual, expected)
    with np.load(folder / "base_predictions_without_labels.npz", allow_pickle=False) as cache:
        return dict(zip(cache["candidate_names"].tolist(), cache["base"].T, strict=True))


def full_oof(frame, values, keep):
    if len(values) == len(frame):
        return values
    if len(values) != int(keep.sum()):
        raise ValueError("Candidate does not match OOF rows")
    estimate = np.full(len(frame), np.nan)
    estimate[keep] = values
    return pd.Series(estimate).groupby(frame.cell, sort=False).transform(
        lambda battery: battery.interpolate(limit_direction="both")).to_numpy()


def banks(label, frame, folds, *, preserve_teacher=False):
    keep = scoreable(frame)
    profile_root = TABLE / "full_history_profiles" / label
    profile, oof, held, test = load_frozen(profile_root, frame)
    if profile["folds"] != folds:
        raise ValueError(f"{label}: profile and OOF battery folds differ")
    valid = prepared_bank(profile, frame, oof, test)
    sources = [profile_root / "selection.json"]
    track = "causal" if label in ("XJTU_B2", "TJU_B1") else "retrospective"
    folder = TABLE / "validation_upgrade" / label if label == "TJU_B1" else BATCH / track / label
    test_all = test_bank(folder, held)
    dev_all, _, _, _ = old_candidates(label, track, frame, folds, keep)
    allowed = (*COMMON, *(CAUSAL_PIKAN if track == "causal" else OFFLINE))
    for name in allowed:
        if name in dev_all and name in test_all:
            development = full_oof(frame, dev_all[name], keep)
            if preserve_teacher and label == "XJTU_B2":
                valid[name] = smooth(frame, development, "center15")
                test[name] = smooth(held, test_all[name], "center15")
            elif preserve_teacher:
                valid[name], test[name] = development, test_all[name]
            else:
                valid[name] = physical_smooth(frame, development, SMOOTHER)
                test[name] = physical_smooth(held, test_all[name], SMOOTHER)
    sources.append(folder / "selection.json")
    if track == "retrospective":
        folder = TRANSFER / track / label
        lock = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
        bank = test_bank(folder, held)
        dev = read_oof(folder / "pooled_oof.npz", SimpleNamespace(frame=frame, folds=folds))
        for name in TRANSFER_MODELS:
            if name in bank and name in dev:
                policy = lock["choices"][name]["policy"]
                valid[name] = physical_smooth(frame, smooth(frame, dev[name], policy), SMOOTHER)
                test[name] = physical_smooth(held, bank[name], SMOOTHER)
        sources.append(folder / "selection.json")
    if set(valid) != set(test) or not np.isfinite(np.column_stack(list(valid.values()))).all():
        raise ValueError(f"{label}: invalid aligned leaf forecasts")
    return held, valid, test, sources


def bounded_search(judge, names, cap):
    def fit(indices):
        starts = [round_simplex(np.ones(len(indices)) / len(indices))]
        if len(indices) > 1:
            w, converged = judge.continuous(indices, starts[0] / 100)
            if converged and np.isfinite(w).all():
                starts.append(round_simplex(w))
        weights = np.zeros((len(names), len(starts)))
        weights[indices, :] = np.column_stack(starts) / 100
        cost, rmse, mape, worst = judge.costs(weights, len(indices))
        pick = int(np.argmin(cost))
        return dict(validation_cost=float(cost[pick]), validation_rmse=float(rmse[pick]),
                    validation_mape=float(mape[pick]), worst_fold_ratio=float(worst[pick]),
                    weights_pct={names[i]: int(w) for i, w in zip(indices, starts[pick], strict=True)})

    chosen, best = [], None
    for _ in range(min(cap, len(names))):
        recipe, member = min(((fit([*chosen, i]), i) for i in range(len(names)) if i not in chosen),
                             key=lambda pair: pair[0]["validation_cost"])
        if best is not None and recipe["validation_cost"] >= best["validation_cost"] - 1e-10:
            break
        chosen.append(member)
        best = recipe
    return best


def run(label, root, teacher_weights):
    frame, _, folds, _, paths, _ = context(label)
    teaching = label in teacher_weights
    held, valid, test, sources = banks(label, frame, folds, preserve_teacher=teaching)
    if not set(frame.cell).isdisjoint(held.cell):
        raise ValueError(f"{label}: test and OOF batteries overlap")
    keep = scoreable(frame)
    labeled = frame.loc[keep].reset_index(drop=True)
    reserve = int(label == "XJTU_B5" and teaching)
    if teaching:
        teacher = teacher_weights[label]["weights_pct"]
        valid = {name: valid[name] for name in teacher}
        teacher_prediction = sum(weight / 100 * valid[name] for name, weight in teacher.items())
        objective_target = labeled.assign(target=teacher_prediction[keep])
    else:
        objective_target = labeled
    bank = {name: pred[keep] for name, pred in valid.items()}
    judge = Validation(objective_target, folds, bank)
    recipe = bounded_search(judge, list(valid), MAX_MODELS - reserve)
    if teaching:
        recipe["teacher_fit_rmse"] = recipe.pop("validation_rmse")
        recipe["teacher_fit_mape"] = recipe.pop("validation_mape")
        actual = Validation(labeled, folds, bank)
        vector = np.array([[recipe["weights_pct"].get(name, 0) / 100] for name in bank])
        rmse, mape = actual.errors(vector)
        recipe.update(validation_rmse=float(rmse[0, 0]), validation_mape=float(mape[0, 0]))
    weights = recipe["weights_pct"]
    recipe["model_count"] = len(weights) + reserve
    name = "compact_distilled" if teaching else "compact_oof"
    folder = root / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "selection.json"
    lock = dict(max_models=MAX_MODELS, folds=folds, input_history="full_record",
                selection_target="archived_teacher_oof" if teaching else "measured_oof",
                calibration="sensor_profile" if reserve else None,
                smoothing="center15 in teacher base branch" if teaching and not reserve else (
                    "archive profile calibration" if reserve else SMOOTHER),
                source_locks={p.relative_to(TABLE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sources},
                subsets=[dict(recipe, recipe=name)])
    if teaching:
        lock["teacher_recipe"] = teacher_weights[label]["recipe"]
        lock["teacher_weights_pct"] = teacher
    # Match the CRLF line endings of the archived Liu files on all platforms.
    path.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\r\n")
    postprocess = None
    if reserve:
        dev_frame, dev_views, _ = dataset(label)
        test_frame, test_views, _ = dataset(label, test=True)
        pd.testing.assert_frame_equal(dev_frame, frame)
        pd.testing.assert_frame_equal(test_frame, held)
        dev_pred = sum(weight / 100 * valid[model] for model, weight in weights.items())

        def postprocess(matrix):
            _, calibrated = residual_profile(SimpleNamespace(frame=frame, views=dev_views), held,
                                             test_views, dev_pred, matrix[:, 0])
            return calibrated[:, None]

    evaluate_forecasts(label, tuple(weights), path.read_bytes(), held,
                       {key: test[key] for key in weights}, paths, folder, postprocess=postprocess)
    return pd.read_csv(folder / "all_subset_metrics.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--output", type=Path, default=TABLE / "compact_five")
    parser.add_argument("--teacher-components", type=Path,
                        default=PROCESSED_RESULTS / "full_history"
                        / "displayed_recipe_components.json")
    args = parser.parse_args()
    teacher = json.loads(args.teacher_components.read_text(encoding="utf-8"))
    teacher = {label: teacher[label] for label in ("XJTU_B2", "XJTU_B5")}
    with threadpool_limits(limits=2):
        rows = [run(label, args.output, teacher) for label in args.groups]
    pd.concat(rows, ignore_index=True).to_csv(args.output / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
