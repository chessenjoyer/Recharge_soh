"""Fix a five-checkpoint budget for ReCharge on the published NCM split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.liu.pikan_full_history_profiles import nearest_curves
from soh.liu.pikan_xjtu_shape_smoothing import physical_smooth
from soh.xjtu.xjtu_matched_upgrade import past_only_filter
from soh.yohannes.xjtu_ncm_full_history import full_history_tensors
from soh.yohannes.xjtu_ncm_model_refresh import blend_weights, split_features, validation_residuals
from soh.yohannes.xjtu_physics_matched import CausalTransformer, infer
from soh.yohannes.xjtu_piekan_matched_benchmark import checked_archive, inputs, metric
from soh.constants import (
    MAX_ENSEMBLE_MODELS as MAX_MODELS,
    PROJECT_ROOT as ROOT,
    XJTU_NCM_COMPACT_OUTPUT as OUTPUT,
    XJTU_PHYSICS_MATCHED_FEATURES as FEATURES,
)


def sparse_weights(predictions, target, cap, required=None):
    """Forward search over distinct models using validation RMSE and MAPE."""
    names = list(predictions)
    if not names or not 0 < cap <= MAX_MODELS or (required is not None and required not in predictions):
        raise ValueError("Invalid candidate pool")
    cap = min(cap, len(names))
    _, scales = validation_residuals(np.column_stack(list(predictions.values())), target)
    anchor = .1 if required is not None else 0.
    current = [required] if required is not None else []
    best_score, best = float("inf"), None

    def fit(members):
        matrix = np.column_stack([predictions[name] for name in members])
        controlled = (1 - anchor) * matrix + anchor * matrix[:, :1]
        weights = (1 - anchor) * blend_weights(controlled, target)
        weights[0] += anchor
        weights = {name: float(weight) for name, weight in zip(members, weights, strict=True) if weight > 0}
        error = matrix @ np.array([weights.get(name, 0.) for name in members]) - target
        rates = [np.sqrt(np.mean(error ** 2)), np.mean(np.abs(error / target))]
        # The small size penalty favours the simpler model at nearly equal accuracy.
        return float(np.mean(rates / scales) + .002 * (len(weights) - 1)), weights

    if current:
        best_score, best = fit(current)
    while len(current) < cap:
        candidates = [(fit([*current, name]), name) for name in names if name not in current]
        if not candidates:
            break
        (score, weights), member = min(candidates, key=lambda item: item[0][0])
        if score >= best_score - 1e-10:
            break
        current.append(member)
        best_score, best = score, weights
    if best is None:
        raise ValueError("No compact recipe found")
    return best_score, best


def checkpoint_predictors(short_root, full_root, data, prepared, *, required=None):
    source = json.loads((short_root / "protocol.json").read_text(encoding="utf-8"))
    short_names = ("Transformer", "PI-Transformer")
    short_members = {f"{name} seed {seed}" for name in short_names for seed in source["seeds"]}
    full = None
    if required is None or not set(required).issubset(short_members):
        full = json.loads((full_root / "selection.json").read_text(encoding="utf-8"))
    for part, key in (("train", "train"), ("validation", "val"), ("test", "test")):
        expected = data[f"{key}_cells"]
        if source[f"{part}_cells"] != expected or (full is not None and full[f"{part}_cells"] != expected):
            raise ValueError(f"Checkpoint {part} split differs from NCM")
    if source["features"] != list(FEATURES) or any(
            source["configs"][model]["window"] != prepared["valid"][0][0].shape[1] for model in short_names):
        raise ValueError("Archived Transformer checkpoint schema differs from the input")
    if full is not None and full["input_history"] != "full_record":
        raise ValueError("Full-profile weights require a full-record training protocol")
    files = {}

    def loaders(root, names, seeds, tensors):
        for name in names:
            splits = tensors(name)
            example = splits["valid"][0][0]
            for seed in seeds:
                member = f"{name} seed {seed}"
                if required is not None and member not in required:
                    continue
                filename = root / "checkpoints" / f"{name}_{seed}.pth"
                files[member] = filename
                model = CausalTransformer(example.shape[1], input_dim=example.shape[2])
                model.load_state_dict(torch.load(filename, map_location="cpu", weights_only=True))

                def predict(part, model=model, splits=splits):
                    return infer(model, splits[part][0]).numpy().ravel().astype(float)

                yield member, predict

    short = dict(loaders(short_root, short_names, source["seeds"], lambda _: prepared))
    full_models = {}
    if full is not None:
        segments = {item["segments"] for item in full["models"].values()}
        by_segments = {n: full_history_tensors(data, prepared, torch.device("cpu"), n) for n in segments}
        full_models = dict(loaders(full_root, full["models"], full["seeds"],
                                   lambda name: by_segments[full["models"][name]["segments"]]))
    if required is not None and set(files) != set(required):
        raise ValueError(f"Unknown NCM checkpoint names: {set(required) - set(files)}")
    return short, full_models, files


def run(short_root, full_root, output):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    data, _, _, _, meta = inputs()
    prepared, tables, _, profiles = split_features(data, meta)
    short, full, files = checkpoint_predictors(short_root, full_root, data, prepared)
    profile_name = "ProfileCurveNeighbor3 + past11"
    smoothing = (1, 0, 0)

    def profile(part):
        forecast = nearest_curves(tables["train"], tables[part], profiles["train"], profiles[part],
                                  np.ones(len(tables["train"]), dtype=bool), 3)
        frame = tables[part][["cell", "cycle"]].assign(prediction=forecast)
        return past_only_filter(frame, 11, 1).prediction.to_numpy()

    validation = meta["valid"]
    short_validation = {name: predict("valid") for name, predict in short.items()}
    pools = {
        "profile_blend": (short_validation | {profile_name: profile("valid")}, profile_name),
        "smooth_record": ({name: physical_smooth(tables["valid"], values, smoothing)
                           for name, values in short_validation.items()}, None),
        "pitransformer_profile": ({name: fn("valid") for name, fn in full.items()
                                   if name.startswith("FullHistoryPITransformer ")}, None),
        "transformer_profile": ({name: fn("valid") for name, fn in full.items()
                                 if name.startswith("FullHistoryTransformer ")}, None),
    }
    recipes = {}
    for name, (candidates, required) in pools.items():
        cost, weights = sparse_weights(candidates, validation.target.to_numpy(dtype=float), MAX_MODELS, required)
        pred = sum(weight * candidates[component] for component, weight in weights.items())
        recipes[name] = dict(weights=weights, models=len(weights), objective=cost,
                             validation=metric(validation.assign(prediction=pred)))
        print(f"{name}: {weights}", flush=True)
    selected_files = set().union(*(recipe["weights"] for recipe in recipes.values())) & files.keys()
    hashes = {name: hashlib.sha256(files[name].read_bytes()).hexdigest() for name in sorted(selected_files)}
    locked = dict(max_models=MAX_MODELS, smoothing=smoothing, profile_min_weight=.1,
                  train_cells=data["train_cells"], validation_cells=data["val_cells"],
                  test_cells=data["test_cells"], test_rows=len(meta["test"]), recipes=recipes,
                  checkpoint_sha256=hashes)
    payload = (json.dumps(locked, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (output / "selection.json").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    truth = meta["test"]
    checked_archive(data, truth)
    predictions = []
    records = []
    for name, recipe in recipes.items():
        estimates = {}
        for member in recipe["weights"]:
            if member == profile_name:
                pred = profile("test")
            elif member in short:
                pred = short[member]("test")
                if name == "smooth_record":
                    pred = physical_smooth(tables["test"], pred, smoothing)
            else:
                pred = full[member]("test")
            estimates[member] = pred
        combined = sum(weight * estimates[member] for member, weight in recipe["weights"].items())
        frame = truth.assign(prediction=combined)
        records.append(dict(recipe=name, models=recipe["models"], locked_sha256=digest, **metric(frame)))
        predictions.append(frame.assign(recipe=name))
    pd.concat(predictions, ignore_index=True).to_csv(output / "test_predictions.csv", index=False)
    table = pd.DataFrame(records)
    table.to_csv(output / "comparison.csv", index=False)
    print(table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-root", type=Path, default=ROOT / "artifacts" / "xjtu_physics_matched")
    parser.add_argument("--full-root", type=Path, default=ROOT / "artifacts" / "xjtu_ncm_full_history")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.short_root, args.full_root, args.output)


if __name__ == "__main__":
    main()
