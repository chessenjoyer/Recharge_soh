"""Train full-record models and evaluate a shared NCM portfolio by charge regime."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from soh.liu.pikan_full_history_profiles import nearest_curves
from soh.liu.pikan_xjtu_shape_smoothing import physical_smooth
from soh.xjtu.xjtu_matched_upgrade import past_only_filter
from soh.yohannes.xjtu_ncm_compact import checkpoint_predictors, sparse_weights
from soh.yohannes.xjtu_ncm_full_history import full_history_tensors
from soh.yohannes.xjtu_ncm_model_refresh import split_features
from soh.yohannes.xjtu_piekan_matched_benchmark import checked_archive, inputs, metric, other_archived_models
from soh.constants import (
    MAX_ENSEMBLE_MODELS as MAX_MODELS,
    PROJECT_ROOT as ROOT,
    XJTU_PIEKAN_MATCHED_BENCHMARK_ARCHIVE as ARCHIVE,
    XJTU_PIEKAN_MATCHED_BENCHMARK_AUTHOR as AUTHOR,
    XJTU_NCM_REGIMES_OUT as OUT,
    XJTU_NCM_REGIMES_PROFILE as PROFILE,
    XJTU_NCM_REGIMES_PROFILE_SEGMENTS as PROFILE_SEGMENTS,
    XJTU_NCM_REGIMES_REGIMES as REGIMES,
    XJTU_NCM_REGIMES_RELEASE as RELEASE,
)


def charge_mode(frame):
    mode = frame.cell.str.split("_", n=1).str[0]
    if not mode.isin(REGIMES).all():
        raise ValueError("Unknown NCM charging regime")
    return mode


def blend(predictions, weights):
    return sum(weight * predictions[name] for name, weight in weights.items())


def fit_regime_models(data, prepared, tables, features):
    complete = full_history_tensors(data, prepared, torch.device("cpu"), PROFILE_SEGMENTS)
    x = {}
    for part, table in tables.items():
        feature_count = data[part].dataset.tensors[0].shape[1]
        profile_width = 2 * PROFILE_SEGMENTS * feature_count
        tokens = complete[part][0][0].numpy()[:, 0, :profile_width]
        modes = charge_mode(table).to_numpy()
        x[part] = np.column_stack((features[part]["full_profile"], tokens,
                                   modes[:, None] == np.asarray(REGIMES)))
    y = tables["train"].target.to_numpy(dtype=float)
    cells = tables["train"].cell
    weights = 1 / cells.map(cells.value_counts()).to_numpy()
    weights /= weights.mean()
    estimators = {
        "RegimeRidge": make_pipeline(StandardScaler(), Ridge(alpha=25)),
        "RegimeExtraTrees": ExtraTreesRegressor(n_estimators=160, min_samples_leaf=4, max_features=.8,
                                               random_state=42, n_jobs=2),
        "RegimeCatBoost": CatBoostRegressor(iterations=450, depth=4, learning_rate=.05, random_seed=42,
                                           verbose=False, allow_writing_files=False, thread_count=2),
    }
    for name, estimator in estimators.items():
        fit_params = {"ridge__sample_weight": weights} if name == "RegimeRidge" else {"sample_weight": weights}
        estimator.fit(x["train"], y, **fit_params)
    return x, estimators


def score_by_regime(truth, predictions):
    rows = []
    mode = charge_mode(truth)
    for model, values in predictions.items():
        result = truth.assign(prediction=values)
        for regime in ("NCM", *REGIMES):
            sample = result if regime == "NCM" else result.loc[mode.eq(regime)]
            rows.append(dict(model=model, regime=regime, test_cells=sample.cell.nunique(),
                             test_rows=len(sample), **metric(sample)))
    return pd.DataFrame(rows)


def score_by_cell(truth, predictions):
    rows = []
    for model, values in predictions.items():
        result = truth.assign(prediction=values)
        for cell, sample in result.groupby("cell", sort=False):
            rows.append(dict(model=model, cell=cell, test_rows=len(sample), **metric(sample)))
    return pd.DataFrame(rows).drop(columns=["cell_macro_rmse", "worst_cell_rmse"])


def fit_3c_specialist(short, tables, meta, x, smooth_weights, smoothing):
    """Train a shrunk residual correction against the full-record 3C baseline."""
    train = tables["train"]
    held = meta["valid"]
    dev_mask = charge_mode(train).eq("3C").to_numpy()
    held_mask = charge_mode(held).eq("3C").to_numpy()

    def baseline(part):
        pred = sum(weight * short[name](part) for name, weight in smooth_weights.items())
        return physical_smooth(tables[part], pred, smoothing)

    dev_base = baseline("train")[dev_mask]
    dev = train.loc[dev_mask]
    weight = 1 / dev.cell.map(dev.cell.value_counts()).to_numpy()
    weight /= weight.mean()
    target = dev.target.to_numpy(dtype=float) - dev_base
    valid_base = baseline("valid")[held_mask]
    labels = held.loc[held_mask]
    valid = {"none": metric(labels.assign(prediction=valid_base))}
    models = {}
    for alpha in (50, 250, 1000):
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(x["train"][dev_mask], target, ridge__sample_weight=weight)
        change = np.clip(model.predict(x["valid"][held_mask]), -.007, .007)
        valid[str(alpha)] = metric(labels.assign(prediction=valid_base + .5 * change))
        models[str(alpha)] = model
    chosen = min(valid, key=lambda key: sum(valid[key][m] / valid["none"][m] for m in ("rmse", "mape")))
    return models.get(chosen), dict(selected=chosen, validation=valid, train_cells=sorted(set(dev.cell)), shrink=.5,
                                    residual_clip=.007)


def run(short_root, full_root, compact_path, output, *, author=AUTHOR, refit=None):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    source_payload = compact_path.read_bytes()
    compact = json.loads(source_payload)
    data, _, _, _, meta = inputs(author=author)
    prepared, tables, features, profiles = split_features(data, meta)
    for part, attr in (("train", "train"), ("validation", "val"), ("test", "test")):
        if compact[f"{part}_cells"] != data[f"{attr}_cells"]:
            raise ValueError(f"Different NCM {part} batteries in the compact source")
    prior = {name: compact["recipes"][name]["weights"] for name in ("profile_blend", "smooth_record")}
    checkpoint_names = sorted(set().union(*prior.values()) - {PROFILE})
    if len(checkpoint_names) + 2 > MAX_MODELS:
        raise ValueError("The shared portfolio cannot hold the source checkpoints, KNN and one trained model")
    if refit is None:
        short, _, files = checkpoint_predictors(short_root, full_root, data, prepared, required=set(checkpoint_names))
        hashes = {name: hashlib.sha256(files[name].read_bytes()).hexdigest() for name in checkpoint_names}
        if any(hashes[name] != compact["checkpoint_sha256"][name] for name in checkpoint_names):
            raise ValueError("A source checkpoint has changed")
    else:
        short, hashes = refit(data, prepared, checkpoint_names)

    x, estimators = fit_regime_models(data, prepared, tables, features)
    truth = meta["valid"]
    mode = charge_mode(truth)
    y = truth.target.to_numpy(dtype=float)
    val_model = {name: estimator.predict(x["valid"]) for name, estimator in estimators.items()}
    losses = {name: float(np.mean([metric(truth.loc[mode.eq(r)].assign(
        prediction=prediction[mode.eq(r)]))["rmse"] for r in REGIMES])) for name, prediction in val_model.items()}
    selected_model = min(losses, key=losses.get)
    print(f"Trained {len(estimators)} full-record models. Validation selected {selected_model}.", flush=True)
    smoothing = tuple(compact["smoothing"])

    def features_for(part):
        table = tables[part]
        raw = {name: short[name](part) for name in checkpoint_names}
        knn = nearest_curves(tables["train"], table, profiles["train"], profiles[part],
                             np.ones(len(tables["train"]), dtype=bool), 3)
        profile = past_only_filter(table.assign(prediction=knn), 11, 1).prediction.to_numpy()
        raw[PROFILE] = profile
        smoothed = {name: physical_smooth(table, raw[name], smoothing) for name in checkpoint_names}
        trained = estimators[selected_model].predict(x[part])
        return raw | {selected_model: trained}, smoothed | {PROFILE: profile, selected_model: trained}

    raw, smoothed = features_for("valid")
    routing = {}
    for regime in REGIMES:
        keep = mode.eq(regime).to_numpy()
        options = {name: dict(bank=bank, weights=prior[name]) for name, bank in (
            ("profile_blend", "raw"), ("smooth_record", "smooth"))}
        for bank_name, bank, required in (("raw", raw, PROFILE), ("smooth", smoothed, None)):
            _, weights = sparse_weights({name: value[keep] for name, value in bank.items()}, y[keep],
                                        MAX_MODELS, required)
            options[f"refit_{bank_name}"] = dict(bank=bank_name, weights=weights)
        result = {}
        for name, option in options.items():
            bank = raw if option["bank"] == "raw" else smoothed
            values = blend(bank, option["weights"])[keep]
            result[name] = metric(truth.loc[keep].assign(prediction=values))
        scale = {key: result["profile_blend"][key] for key in ("rmse", "mape")}
        winner = min(result, key=lambda name: sum(result[name][key] / scale[key] for key in scale))
        routing[regime] = dict(selected=winner, **options[winner], validation=result)
        print(f"{regime}: {winner} {routing[regime]['weights']}", flush=True)

    portfolio = sorted(set().union(*(item["weights"] for item in routing.values())))
    if len(portfolio) > MAX_MODELS:
        raise ValueError("The union of selected models exceeds the inference budget")
    correction, specialist = fit_3c_specialist(short, tables, meta, x, prior["smooth_record"], smoothing)
    specialist_portfolio = sorted(set().union(*prior.values()))
    if correction is not None:
        specialist_portfolio.append("3C residual Ridge")
    if len(specialist_portfolio) > MAX_MODELS:
        raise ValueError("The 3C specialist portfolio exceeds the inference budget")
    lock = dict(train_cells=data["train_cells"], validation_cells=data["val_cells"], test_cells=data["test_cells"],
                test_rows=len(meta["test"]), source_compact_sha256=hashlib.sha256(source_payload).hexdigest(),
                checkpoint_sha256=hashes, selected_new_model=selected_model, new_model_selection=losses,
                portfolio=portfolio, max_models=MAX_MODELS, input_history="full_record", routing=routing,
                specialist_3c=specialist | {"portfolio": specialist_portfolio, "smooth_weights": prior["smooth_record"],
                                           "other_weights": prior["profile_blend"]})
    payload = (json.dumps(lock, ensure_ascii=False, indent=2) + "\n").encode()
    (output / "selection.json").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    truth = meta["test"]
    archive = author / ARCHIVE.relative_to(AUTHOR)
    authors = checked_archive(data, truth, archive=archive) + other_archived_models(truth, archive=archive)
    raw, smoothed = features_for("test")
    mode = charge_mode(truth)
    prediction = np.empty(len(truth))
    for regime, config in routing.items():
        keep = mode.eq(regime).to_numpy()
        bank = raw if config["bank"] == "raw" else smoothed
        prediction[keep] = blend(bank, config["weights"])[keep]
    compact_pred = blend(raw, prior["profile_blend"])
    is_3c = mode.eq("3C").to_numpy()
    specialist_pred = compact_pred.copy()
    specialist_pred[is_3c] = blend(smoothed, prior["smooth_record"])[is_3c]
    if correction is not None:
        specialist_pred[is_3c] += .5 * np.clip(correction.predict(x["test"][is_3c]), -.007, .007)
    predictions = {"ReCharge 3C specialist": specialist_pred, "ReCharge regime": prediction,
                   "ReCharge compact": compact_pred}
    for name in ("PI-EKAN", "EKAN"):
        runs = [frame.prediction.to_numpy() for frame in authors if frame.model.iat[0] == name + " (author archive)"]
        predictions[name] = np.mean(runs, axis=0, dtype=float)
    scores = score_by_regime(truth, predictions).assign(locked_sha256=digest)
    scores.to_csv(output / "comparison.csv", index=False)
    cells = score_by_cell(truth, predictions).assign(locked_sha256=digest)
    cells.to_csv(output / "per_cell.csv", index=False)
    truth.assign(**predictions).to_csv(output / "test_predictions.csv", index=False)
    if refit is not None:
        members = {name: raw[name] for name in [*checkpoint_names, PROFILE]}
        members.update({name: predictor.predict(x["test"]) for name, predictor in estimators.items()})
        member_scores = score_by_regime(truth, members)
        if correction is not None:
            # The residual model belongs to the 3C baseline and has no standalone SoH output.
            member_scores = pd.concat(
                [member_scores, scores.loc[scores.model.eq("ReCharge 3C specialist") & scores.regime.eq("3C"),
                                           member_scores.columns]],
                ignore_index=True,
            )
        member_scores.to_csv(output / "members.csv", index=False)
    print(scores[["model", "regime", "test_rows", "rmse", "mape"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-root", type=Path, default=ROOT / "artifacts" / "xjtu_physics_matched")
    parser.add_argument("--full-root", type=Path, default=ROOT / "artifacts" / "xjtu_ncm_full_history")
    parser.add_argument("--compact", type=Path, default=RELEASE / "ncm_compact_selection.json")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.short_root, args.full_root, args.compact, args.output)


if __name__ == "__main__":
    main()
