"""Rebuild the models behind the eleven released Liu rows from battery CSVs."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from recharge_baseline.pikan_catboost import author_module
from soh.constants import (
    LIU_CHECKOUT,
    LIU_COHORTS,
    LIU_COMMIT,
    LIU_SNAPSHOT,
    PROCESSED_RESULTS,
    REPLAY_METRICS,
    TABLE71_BLENDS_NAMES,
    XJTU_BATCH_IMPROVEMENT_GROUPS,
    XJTU_RW_FILTER_BLEND_AUDIT_FILTERS,
)
from soh.liu import pikan_table71, pikan_xjtu_b1_robust_loss, pikan_xjtu_transfer_physics
from soh.liu.pikan_author_honest_blends import (
    author_class,
    offline_charge,
    offline_minmax,
    predict_author,
    predict_extra,
    smooth,
)
from soh.liu.pikan_causal_blend_search import learner, profiles, scoreable
from soh.liu.pikan_full_history import read_profiles, take
from soh.liu.pikan_full_history_profiles import fit as fit_profiles
from soh.liu.pikan_wide_blends import predict_added
from soh.liu.pikan_xjtu_shape_smoothing import physical_smooth, residual_profile
from soh.liu.pikan_validation_upgrade import fit as fit_soft_opt
from soh.release.evaluation import metrics_on_liu, verify_commit
from soh.release.summary import read_replay_recipes
from soh.xjtu.xjtu_rw_filter_blend_audit import predict_filters


def cohort_paths(label, repo):
    dataset, batch, group, nominal = LIU_COHORTS[TABLE71_BLENDS_NAMES.index(label)]
    train, test = pikan_table71.cell_files(dataset, batch, group, repo=repo)
    return train, test, nominal


def checked_split(label, train, held, folds):
    split = folds[label]
    if set(train.cell) != set(split["validation_folds"]) or set(held.cell) != set(split["test_cells"]):
        raise ValueError(f"{label}: battery split differs from the release")
    if not set(train.cell).isdisjoint(held.cell) or "target" in held:
        raise ValueError(f"{label}: train/test overlap or targets supplied to inference")


def extra(name, dev, x, z, raw, query):
    train = scoreable(dev)
    return predict_extra(name, x[train], dev.target.to_numpy()[train], z,
                         offline_charge(raw[train]), offline_charge(query))


def fit_basic(label, train_set, held_set, plan, device):
    dev, x = train_set
    held, z = held_set
    if label == "MIT":
        name = "ExtraTrees_history"
        bank = {name: predict_added(name, dev, x["CatBoost_history"], np.flatnonzero(scoreable(dev)),
                                    z["CatBoost_history"], device=device)}
    elif label == "XJTU_B3":
        name = "Offline_TrendKernel"
        bank = {name: extra(name, dev, x["sensor_history"], z["sensor_history"],
                            x["CatBoost_raw"], z["CatBoost_raw"])}
    else:
        bank = fit_profiles(train_set, held_set)
    return {name: smooth(held, bank[name], plan["filters"][name]) for name in plan["weights_pct"]}


def fit_wide(train_set, held_set, plan, kan, device):
    dev, x = train_set
    held, z = held_set
    indices = np.flatnonzero(scoreable(dev))
    filters = plan["wide_filters"]
    bank = {}
    if "NeuralFilter" in filters:
        configs = {"NeuralFilter": XJTU_RW_FILTER_BLEND_AUDIT_FILTERS["NeuralFilter"]}
        bank = predict_filters(dev, x["CatBoost_raw"], held, z["CatBoost_raw"], kan, device,
                               train_options=plan["filter_training"], configurations=configs)
    for name in filters:
        if name in bank:
            continue
        if name in ("MLP_history", "ExtraTrees_history"):
            bank[name] = predict_added(name, dev, x["CatBoost_history"], indices, z["CatBoost_history"],
                                       device=device)
        else:
            bank[name] = learner(name, dev, x[name], indices, z[name], kan, device)
    return {name: smooth(held, bank[name], policy) for name, policy in filters.items()}


def fit_offline(train_set, held_set, filters, medium, device):
    dev, x = train_set
    held, z = held_set
    if not filters:
        return {}
    a, b = offline_minmax(dev, x["CatBoost_raw"][:, :17]), offline_minmax(held, z["CatBoost_raw"][:, :17])
    bank = {}
    for name, policy in filters.items():
        if name == "Author_PIKAN_medium":
            raw = predict_author(medium, dev, a, b, "offline", name, fast_original=True, device=device)
        else:
            raw = extra(name, dev, a, b, x["CatBoost_raw"], z["CatBoost_raw"])
        bank[name] = smooth(held, raw, policy)
    return bank


def fit_transfer_ridge(held, z, folds, repo):
    cohorts = {}
    for label in XJTU_BATCH_IMPROVEMENT_GROUPS:
        paths, test, nominal = cohort_paths(label, repo)
        frame, views = profiles(paths, nominal, with_targets=True, repo=repo)
        cohorts[label] = pikan_xjtu_transfer_physics.Cohort(frame, views, folds[label]["validation_folds"], test)
    train, x, _, _ = pikan_xjtu_transfer_physics.combine_development(cohorts, "retrospective")
    if not set(train.cell).isdisjoint(held.cell):
        raise ValueError("Transfer training includes a test battery")
    features = pikan_xjtu_transfer_physics.transfer_features("XJTU_B4", held, z, "retrospective")
    return pikan_xjtu_transfer_physics.fit_pooled(train, x, held, features)["TransferRidge"]


def fit_compact(label, train_set, held_set, plan, author, medium, device):
    dev, x = train_set
    held, z = held_set
    bank = fit_wide(train_set, held_set, plan, author.KAN, device)
    bank.update(fit_offline(train_set, held_set, plan.get("offline_filters", {}), medium, device))
    if label == "XJTU_B2":
        a, b = x["CatBoost_raw"][:, :17], z["CatBoost_raw"][:, :17]
        settings = plan["medium"]
        variant = settings["configuration"]
        medium_predictions = predict_author(medium, dev, a, b, "causal", variant, fast_original=True, device=device)
        bank["PIKAN_Medium_retrained"] = smooth(held, medium_predictions, settings["filter"])
        settings = plan["soft_opt"]
        raw = fit_soft_opt(author.PIKAN_opt, dev, a, b, device=device)[settings["snapshot"]]
        bank["PIKAN_Opt_soft_age"] = smooth(held, raw, settings["filter"])
        return {name: smooth(held, value, "center15") for name, value in bank.items()}
    if isinstance(plan["smoothing"], list):
        return {name: physical_smooth(held, value, tuple(plan["smoothing"])) for name, value in bank.items()}
    return bank


def weighted(weights, bank):
    if set(weights) != set(bank) or sum(weights.values()) != 100:
        raise ValueError("Refit members or weights differ from the published recipe")
    return sum(weight / 100 * bank[name] for name, weight in weights.items())


def fit_b5_calibration(train_set, held_set, plan, folds, bank, author, medium, device):
    dev, x = train_set
    held, z = held_set
    weights = plan["weights_pct"]
    development = np.full(len(dev), np.nan)
    # Calibrate only on out-of-fold predictions for development batteries.
    assignment = dev.cell.map(folds)
    for fold in sorted(set(assignment)):
        hold = assignment.eq(fold).to_numpy()
        cv_train = take(dev, x, ~hold)
        cv_hold = take(dev, x, hold, targets=False)
        fold_bank = fit_compact("XJTU_B5", cv_train, cv_hold, plan, author, medium, device)
        development[hold] = weighted(weights, fold_bank)
    if not np.isfinite(development).all():
        raise ValueError("B5 out-of-fold predictions are incomplete")
    keep = scoreable(dev)
    # The historical compact builder interpolated gaps after selecting eligible rows.
    # All B5 members use the same eligible rows, so interpolation commutes with weighted blending.
    development[~keep] = np.nan
    development = pd.Series(development).groupby(dev.cell, sort=False).transform(
        lambda values: values.interpolate(limit_direction="both")).to_numpy()
    _, fitted = residual_profile(SimpleNamespace(frame=dev, views=x), held, z, development, weighted(weights, bank))
    return fitted


def fit_cohort(label, plan, folds, source, repo, device):
    train_paths, test_paths, nominal = cohort_paths(label, repo)
    if "filters" in plan:
        train_set = read_profiles(train_paths, nominal, repo=repo)
        held_set = read_profiles(test_paths, repo=repo)
        checked_split(label, train_set[0], held_set[0], folds)
        bank = fit_basic(label, train_set, held_set, plan, device)
    else:
        train_set = profiles(train_paths, nominal, with_targets=True, repo=repo)
        held_set = profiles(test_paths, nominal, with_targets=False, repo=repo)
        dev, x = train_set
        held, z = held_set
        checked_split(label, dev, held, folds)
        author = author_module(source)
        medium = author_class(device, repo=repo, author_source=source) if label in (
            "XJTU_B2", "XJTU_B4", "XJTU_B6") else None
        author.device = str(device)
        if label == "XJTU_B1":
            settings = plan["robust"]
            name, snapshot = settings["name"].split(":")
            raw = pikan_xjtu_b1_robust_loss.train(
                author.PIKAN_opt, dev, pikan_xjtu_transfer_physics.opt_features(dev, x),
                pikan_xjtu_transfer_physics.opt_features(held, z), name, device=device,
            )[snapshot]
            bank = {name: pikan_xjtu_b1_robust_loss.postprocess(held, raw, settings["policy"])}
        else:
            bank = fit_compact(label, train_set, held_set, plan, author, medium, device)
            if plan["profile_filters"]:
                estimates = fit_profiles(read_profiles(train_paths, nominal, repo=repo),
                                         read_profiles(test_paths, repo=repo))
                bank.update({name: smooth(held, estimates[name], policy)
                             for name, policy in plan["profile_filters"].items()})
            if "transfer_filter" in plan:
                transfer = fit_transfer_ridge(held, z, folds, repo)
                bank["TransferRidge"] = physical_smooth(held, smooth(held, transfer, plan["transfer_filter"]),
                                                        tuple(plan["smoothing"]))
            if label == "XJTU_B5":
                fitted = fit_b5_calibration(train_set, held_set, plan, folds[label]["validation_folds"],
                                            bank, author, medium, device)
                return held.assign(prediction=fitted), bank
    return held_set[0].assign(prediction=weighted(plan["weights_pct"], bank)), bank


def run(artifacts, output, plans, groups, device):
    repo, source = artifacts / LIU_CHECKOUT, artifacts / LIU_SNAPSHOT
    verify_commit(repo, LIU_COMMIT)
    folds = json.loads((PROCESSED_RESULTS / "full_history/folds.json").read_bytes())
    fitted, components = {}, {}
    for label in groups:
        fitted[label], components[label] = fit_cohort(label, plans[label], folds, source, repo, device)
        print(f"{label}: refitted {len(components[label])} base models", flush=True)

    # No capacity from a test battery is used until the entire fit has completed.
    author_out = output / "liu_author"
    pikan_table71.run(author_source=source, repo=repo, output=author_out, artifacts=artifacts)
    truth = pd.read_csv(author_out / "test_predictions.csv")
    references = {row["label"]: row for row in read_replay_recipes()}
    scores, predictions, member_scores = [], [], []
    for label in groups:
        dataset, _, group, _ = LIU_COHORTS[TABLE71_BLENDS_NAMES.index(label)]
        part = truth.loc[truth.dataset.eq(dataset) & truth.group.eq(group)].copy()
        forecast, bank = fitted[label], components[label]
        aligned, errors, omitted = metrics_on_liu(part, forecast)
        ref, plan = references[label], plans[label]
        if (part.cell.nunique(), len(part)) != (ref["test_cells"], ref["matched_rows"]):
            raise ValueError(f"{label}: test coverage differs from the release")
        record = dict(label=label, recipe=plan["recipe"], test_batteries=part.cell.nunique(),
                      matched_cycles=len(part), scored_cycles=len(part) - omitted)
        for metric, score in zip(REPLAY_METRICS, errors, strict=True):
            record.update({f"recharge_{metric}": score, f"paper_{metric}": ref[f"paper_{metric}"],
                           f"gain_{metric}_pct": 100 * (1 - score / ref[f"paper_{metric}"])})
        scores.append(record)
        predictions.append(part.assign(label=label, recharge=aligned))
        for member, values in bank.items():
            _, errors, _ = metrics_on_liu(part, forecast.assign(prediction=values))
            member_scores.append(dict(label=label, model=member, weight_pct=plan["weights_pct"][member],
                                      **dict(zip(REPLAY_METRICS, errors, strict=True))))
    pd.DataFrame(scores).to_csv(output / "liu.csv", index=False)
    pd.DataFrame(member_scores).to_csv(output / "liu_members.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "liu_test_predictions.csv", index=False)
