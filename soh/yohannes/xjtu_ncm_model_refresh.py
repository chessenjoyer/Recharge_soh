"""Fit the Table 7.1 model families on the IAW-PI-EKAN NCM split."""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from soh.liu.pikan_author_honest_blends import smooth
from soh.liu.pikan_full_history_profiles import basis, nearest_curves, profile_features
from soh.xjtu.xjtu_matched_upgrade import TrendKernel, past_only_filter
from soh.yohannes.xjtu_physics_matched import CausalTransformer, infer, tensors
from soh.yohannes.xjtu_piekan_matched_benchmark import checked_archive, inputs, metric, other_archived_models
from soh.constants import (
    DEFAULT_SEED as SEED,
    XJTU_NCM_MODEL_REFRESH_OUT as OUT,
    XJTU_PIEKAN_MATCHED_BENCHMARK_SEEDS as SEEDS,
)


def history(window, observed):
    """Current values, change from the first valid row, and window statistics."""
    row = window.numpy()
    mask = observed.numpy()
    count = mask.sum(axis=1, keepdims=True)
    average = (row * mask[:, :, None]).sum(axis=1) / count
    variance = ((row - average[:, None]) ** 2 * mask[:, :, None]).sum(axis=1) / count
    anchor = row[np.arange(len(row)), mask.argmax(axis=1)]
    return np.column_stack([row[:, -1], row[:, -1] - anchor, average, np.sqrt(variance), count])


def split_features(data, meta):
    prepared = tensors(data, torch.device("cpu"), 10)
    tables, track_features, profiles = {}, {}, {}
    for part in ("train", "valid", "test"):
        window, observed = prepared[part][0]
        cells = data["sample_cells"][part]
        cycles = data["sample_cycle_indices"][part]
        table = pd.DataFrame({"cell": cells, "cycle": cycles})
        if part != "test":
            table["target"] = prepared[part][2].numpy().ravel()
        if part != "train":
            pd.testing.assert_frame_equal(table[["cell", "cycle"]], meta[part][["cell", "cycle"]])
        tables[part] = table
        current = window[:, -1].numpy()
        past = history(window, observed)
        profile = profile_features(table, current, fields=tuple(range(current.shape[1] - 1)))
        profiles[part] = profile
        track_features[part] = {"past": past, "full_profile": np.column_stack([past, profile])}
    return prepared, tables, track_features, profiles


def build_candidates(track, tables, features, profiles):
    source = features["train"][track]
    y = tables["train"].target.to_numpy()
    full = track == "full_profile"
    for depth in (3, 5):
        yield f"CatBoost d{depth}", CatBoostRegressor(
            iterations=450, depth=depth, learning_rate=.05, random_seed=SEED,
            allow_writing_files=False, thread_count=3, verbose=False,
        ).fit(source, y), track
    for leaves in (3, 10):
        yield f"ExtraTrees leaf{leaves}", ExtraTreesRegressor(
            n_estimators=160, min_samples_leaf=leaves, max_features=.8, random_state=SEED, n_jobs=3,
        ).fit(source, y), track
    rows = np.linspace(0, len(y) - 1, min(2800, len(y)), dtype=int)
    for alpha in (.1, .5):
        yield f"TrendKernel a{alpha}", TrendKernel(alpha=alpha).fit(source[rows], y[rows]), track
    if full:
        context = basis(profiles["train"])
        yield "ProfileSplineRidge", make_pipeline(StandardScaler(), Ridge(alpha=1.5)).fit(context, y), "spline"


def base_predictions(part, candidates, tables, features, profiles, neural, track):
    results = {name: model.predict(basis(profiles[part]) if view == "spline" else features[part][view])
               for name, model, view in candidates}
    results.update({name: predict(part) for name, predict in neural.items()})
    if track == "full_profile":
        for k in (1, 3):
            results[f"ProfileCurveNeighbor{k}"] = nearest_curves(
                tables["train"], tables[part], profiles["train"], profiles[part],
                np.ones(len(tables["train"]), dtype=bool), k,
            )
    return results


def validation_residuals(matrix, truth):
    if (matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0 or truth.shape != (len(matrix),)
            or not np.isfinite(matrix).all() or not np.isfinite(truth).all() or (truth <= 0).any()):
        raise ValueError("Validation requires aligned finite forecasts and positive targets")
    residual = matrix - truth[:, None]
    scales = np.array([np.sqrt((residual ** 2).mean(axis=0)).min(),
                       (np.abs(residual) / truth[:, None]).mean(axis=0).min()])
    return residual, np.maximum(scales, np.finfo(float).eps)


def blend_weights(matrix, truth):
    residual, (rmse_ref, mape_ref) = validation_residuals(matrix, truth)

    def objective(weights):
        error = residual @ weights
        return .5 * (np.sqrt(np.mean(error ** 2)) / rmse_ref + np.mean(np.abs(error / truth)) / mape_ref)

    candidates = np.eye(matrix.shape[1])
    start = min(candidates, key=objective)
    result = minimize(objective, start, method="SLSQP", bounds=[(0., 1.)] * len(start),
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1.},
                      options={"ftol": 1e-10, "maxiter": 100})
    if result.success:
        fitted = np.clip(result.x, 0., 1.)
        fitted[fitted < 1e-5] = 0.
        fitted /= fitted.sum()
        if objective(fitted) <= objective(start):
            return fitted
    return start


def filters(table, predictions, track):
    for name, values in predictions.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Invalid prediction from {name}")
        yield name, values
        frame = table[["cell", "cycle"]].assign(prediction=values)
        for width in (5, 11):
            filtered = past_only_filter(frame, width, 1).prediction.to_numpy()
            yield f"{name} + past{width}", filtered
        if track == "full_profile":
            yield f"{name} + center15", smooth(frame, values, "center15")


def neural_predictors(folder, prepared, data):
    if folder is None:
        return {}
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    for part, source in (("train", "train"), ("validation", "val"), ("test", "test")):
        if protocol[f"{part}_cells"] != data[f"{source}_cells"]:
            raise ValueError(f"Checkpoint split differs: {part}")
    if protocol["seeds"] != list(SEEDS):
        raise ValueError("Expected all ten archived ReCharge seeds")
    predictors = {}
    for name in ("Transformer", "PI-Transformer"):
        window = protocol["configs"][name]["window"]
        if window != 10:
            raise ValueError("Checkpoint window differs from prepared history")
        models = []
        for seed in SEEDS:
            model = CausalTransformer(window)
            state = torch.load(folder / "checkpoints" / f"{name}_{seed}.pth", map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            models.append(model)

        def predict(part, models=models):
            values = [infer(model, prepared[part][0]).numpy().ravel() for model in models]
            return np.mean(values, axis=0, dtype=float)

        predictors[name + " ×10"] = predict
    return predictors


def run(folder):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    data, _, _, _, meta = inputs()
    prepared, tables, features, profiles = split_features(data, meta)
    if set(tables["train"].cell) & (set(tables["valid"].cell) | set(tables["test"].cell)):
        raise ValueError("Training and held-out batteries overlap")
    if set(tables["valid"].cell) & set(tables["test"].cell):
        raise ValueError("Validation and test batteries overlap")
    neural = neural_predictors(folder, prepared, data)
    records, predictions, selections = [], [], {}
    fitted = {}
    validation = tables["valid"]
    for track in ("past", "full_profile"):
        print(f"Fitting {track} candidates", flush=True)
        candidates = list(build_candidates(track, tables, features, profiles))
        valid = base_predictions("valid", candidates, tables, features, profiles, neural, track)
        valid = dict(filters(validation, valid, track))
        scores = {name: metric(validation.assign(prediction=pred)) for name, pred in valid.items()}
        bound = {m: min(score[m] for score in scores.values()) for m in ("mape", "rmse")}
        order = sorted(scores, key=lambda name: max(scores[name][m] / bound[m] for m in bound))
        # Keep distinct model families in the blend even when their smoothed variants score similarly.
        names_by_family = {}
        for name in order:
            family = name.split(" + ")[0].split()[0]
            names_by_family.setdefault(family, name)
        names = list(names_by_family.values())[:6]
        weights = blend_weights(np.column_stack([valid[name] for name in names]), validation.target.to_numpy())
        selections[track] = dict(best=order[0], weights=dict(zip(names, weights.tolist(), strict=True)),
                                 validation=scores)
        fitted[track] = candidates
    (OUT / "selection.json").write_text(
        json.dumps(dict(seed=SEED, train_cells=data["train_cells"], validation_cells=data["val_cells"],
                        test_cells=data["test_cells"], transformer_checkpoints=folder is not None,
                        tracks=selections), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    truth = meta["test"]
    for track, candidates in fitted.items():
        test = base_predictions("test", candidates, tables, features, profiles, neural, track)
        test = dict(filters(tables["test"], test, track))
        weights = selections[track]["weights"]
        best = selections[track]["best"]
        blend = np.column_stack([test[name] for name in weights]) @ np.array(list(weights.values()))
        for selection, name, values in (("validation_best", best, test[best]), ("validation_blend", "Blend", blend)):
            frame = truth.assign(prediction=values)
            records.append(dict(track=track, selection=selection, model=name, **metric(frame)))
            predictions.append(frame.assign(track=track, selection=selection, model=name))
        for name, values in test.items():
            records.append(dict(track=track, selection="candidate", model=name, **metric(truth.assign(prediction=values))))
    reference = checked_archive(data, truth) + other_archived_models(truth)
    for model in ("PI-EKAN (author archive)", "EKAN (author archive)"):
        values = [row.prediction.to_numpy() for row in reference if row.model.iat[0] == model]
        frame = truth.assign(prediction=np.mean(values, axis=0, dtype=float))
        records.append(dict(track="author_archive", selection="mean_prediction", model=model, **metric(frame)))
        predictions.append(frame.assign(track="author_archive", selection="mean_prediction", model=model))
    scores = pd.DataFrame(records)
    scores.to_csv(OUT / "comparison.csv", index=False)
    pd.concat(predictions).to_csv(OUT / "test_predictions.csv", index=False)
    print(scores.loc[scores.selection.ne("candidate")].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-transformers", action="store_true",
                        help="Include the ten selected checkpoints from xjtu_physics_matched.py.")
    args = parser.parse_args()
    folder = OUT.with_name("xjtu_physics_matched") if args.with_transformers else None
    with threadpool_limits(limits=3):
        run(folder)


if __name__ == "__main__":
    main()
