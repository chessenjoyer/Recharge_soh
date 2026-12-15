"""Benchmark ReCharge models with the full recorded charge history on XJTU/NCM."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.liu.pikan_xjtu_shape_smoothing import physical_smooth
from soh.yohannes.xjtu_ncm_model_refresh import (
    base_predictions,
    blend_weights,
    build_candidates,
    filters,
    history,
    neural_predictors,
    split_features,
)
from soh.yohannes.xjtu_physics_matched import infer, save_json, train
from soh.yohannes.xjtu_piekan_matched_benchmark import checked_archive, inputs, metric, other_archived_models
from soh.constants import (
    NCMNetworkConfig as Config,
    XJTU_NCM_FULL_HISTORY_LOCAL_WINDOW as LOCAL_WINDOW,
    XJTU_NCM_FULL_HISTORY_OUT as OUT,
    XJTU_PIEKAN_MATCHED_BENCHMARK_SEEDS as SEEDS,
)


def full_history_tensors(data, prepared, device, segments):
    """Build one full-profile token and one current-cycle token without SoH input."""
    splits = {}
    for part, (left, right, y1, y2, delta) in prepared.items():
        first, second = (tensor.numpy() for tensor in data[part].dataset.tensors[:2])
        cells = np.asarray(data["sample_cells"][part])
        context = np.zeros((len(first), segments * 2 * first.shape[1]), dtype=np.float32)
        age_a = np.empty((len(first), 2), dtype=np.float32)
        age_b = np.empty_like(age_a)
        for cell in dict.fromkeys(cells):
            ids = np.flatnonzero(cells == cell)
            # The author test scores the left endpoints. The last measured feature
            # row is still available as the final right endpoint of the profile.
            complete = np.concatenate((first[ids], second[ids[-1:]]))
            groups = np.array_split(complete, min(segments, len(complete)))
            start, end = complete[[0, -1], -1]
            span = max(float(end - start), 1e-7)
            duration = np.log1p(len(complete)) / 8
            signature = np.concatenate([np.r_[chunk.mean(axis=0), chunk.std(axis=0)] for chunk in groups])
            context[ids, :len(signature)] = signature
            age_a[ids] = np.column_stack(((first[ids, -1] - start) / span, np.full(len(ids), duration)))
            age_b[ids] = np.column_stack(((second[ids, -1] - start) / span, np.full(len(ids), duration)))

        def with_context(pair, age):
            local = np.column_stack((history(*pair), age)).astype(np.float32)
            tokens = np.zeros((len(local), 2, context.shape[1] + local.shape[1]), dtype=np.float32)
            tokens[:, 0, :context.shape[1]] = context
            tokens[:, 1, context.shape[1]:] = local
            return torch.from_numpy(tokens).to(device), torch.ones((len(local), 2), dtype=torch.bool, device=device)

        splits[part] = (with_context(left, age_a), None if right is None else with_context(right, age_b),
                        y1.to(device), None if y2 is None else y2.to(device),
                        None if delta is None else delta.to(device))
    return splits


def run(device, runs, epochs, out):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    data, _, _, _, meta = inputs()
    prepared, tables, features, profiles = split_features(data, meta)
    roles = [set(data[f"{part}_cells"]) for part in ("train", "val", "test")]
    if tuple(map(len, roles)) != (19, 5, 6) or len(set.union(*roles)) != 30:
        raise ValueError("Expected the published NCM split of 30 disjoint cells")
    if len(meta["test"]) != 2536:
        raise ValueError("Expected all 2,536 published test endpoints")

    trial_scores = []
    options = {}
    for segments in (4, 8):
        splits = full_history_tensors(data, prepared, device, segments)
        for physics in (0., 1.):
            config = Config("Transformer", .003, 2, physics, epochs, 1024)
            _, _, stats = train(config, 31, splits, {}, device)
            trial_scores.append(dict(segments=segments, physics=physics, **stats))
            previous = options.get(physics)
            if previous is None or stats["validation_rmse"] < previous[0]:
                options[physics] = stats["validation_rmse"], segments, config
            print(f"Selection: segments={segments} physics={physics:g}, val RMSE={stats['validation_rmse']:.4f}", flush=True)

    model_specs = {}
    validation = tables["valid"]
    valid = {}
    fitted = {}
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    for name, physics in (("FullHistoryTransformer", 0.), ("FullHistoryPITransformer", 1.)):
        _, segments, config = options[physics]
        splits = full_history_tensors(data, prepared, device, segments)
        valid_predictions = []
        fitted[name] = []
        training = []
        for seed in list(SEEDS)[:runs]:
            model, state, stats = train(config, seed, splits, {}, device)
            torch.save(state, checkpoints / f"{name}_{seed}.pth")
            training.append(dict(seed=seed, **stats))
            valid_predictions.append(infer(model, splits["valid"][0]).cpu().numpy().ravel())
            fitted[name].append(model)
            print(f"{name} seed={seed}: val RMSE={stats['validation_rmse']:.4f}, epoch {stats['best_epoch']}",
                  flush=True)
        valid[name] = np.mean(valid_predictions, axis=0, dtype=float)
        model_specs[name] = dict(segments=segments, physics=physics, training=training)
        del splits

    tabular = list(build_candidates("full_profile", tables, features, profiles))
    valid.update(base_predictions("valid", tabular, tables, features, profiles, {}, "full_profile"))
    valid = dict(filters(validation, valid, "full_profile"))
    valid_scores = {name: metric(validation.assign(prediction=pred)) for name, pred in valid.items()}
    floors = {m: min(score[m] for score in valid_scores.values()) for m in ("rmse", "mape")}
    order = sorted(valid_scores, key=lambda name: max(valid_scores[name][m] / floors[m] for m in floors))
    representatives = {}
    for name in order:
        family = name.split(" + ")[0].split()[0]
        representatives.setdefault(family, name)
    best = order[0]
    names = list(representatives.values())[:6]
    weights = dict(zip(names, blend_weights(np.column_stack([valid[name] for name in names]),
                                           validation.target.to_numpy()).tolist(), strict=True))
    save_json(out / "selection.json", dict(train_cells=data["train_cells"], validation_cells=data["val_cells"],
              test_cells=data["test_cells"], test_rows=len(meta["test"]), local_window=LOCAL_WINDOW,
              input_history="full_record", seed_search=31, seeds=list(SEEDS)[:runs], max_epochs=epochs,
              torch_version=torch.__version__, device=str(device),
              models=model_specs, trials=trial_scores, validation=valid_scores, best=best, weights=weights))

    # Model and blend selection above use only the validation batteries.
    test = base_predictions("test", tabular, tables, features, profiles, {}, "full_profile")
    for name, models in fitted.items():
        splits = full_history_tensors(data, prepared, device, model_specs[name]["segments"])
        test[name] = np.mean([infer(model, splits["test"][0]).cpu().numpy().ravel()
                             for model in models], axis=0, dtype=float)
    truth = meta["test"]
    test = dict(filters(tables["test"], test, "full_profile"))
    records, predictions = [], []

    def add(selection, model, pred):
        frame = truth.assign(prediction=pred)
        records.append(dict(selection=selection, model=model, **metric(frame)))
        if selection != "candidate":
            predictions.append(frame.assign(selection=selection, model=model))

    add("validation_best", best, test[best])
    blend = np.column_stack([test[name] for name in weights]) @ np.array(list(weights.values()))
    add("validation_blend", "Blend", blend)
    for name in fitted:
        add("neural", name, test[name])
    for name, pred in test.items():
        add("candidate", name, pred)
    references = checked_archive(data, truth) + other_archived_models(truth)
    for name in ("PI-EKAN (author archive)", "EKAN (author archive)"):
        values = [row.prediction.to_numpy() for row in references if row.model.iat[0] == name]
        add("author_archive", name, np.mean(values, axis=0, dtype=float))
    comparison = pd.DataFrame(records)
    comparison.to_csv(out / "comparison.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "test_predictions.csv", index=False)
    print(comparison.loc[comparison.selection.ne("candidate")].to_string(index=False))


def run_record_smoothing(base_folder, out):
    """Learn the whole-record smoother and combination on validation batteries."""
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    data, _, _, _, meta = inputs()
    prepared, tables, _, _ = split_features(data, meta)
    predictors = neural_predictors(base_folder, prepared, data)
    configs = ((1, 0, 0), (32, 0, 0), (512, 0, 0), (512, 120, .006), (4096, 120, .006))
    validation = meta["valid"]
    validation_models, selected = {}, {}
    for name, predictor in predictors.items():
        raw = predictor("valid")
        choices = [
            (setting, physical_smooth(tables["valid"], raw, setting)) for setting in configs
        ]
        scores = [metric(validation.assign(prediction=estimate)) for _, estimate in choices]
        floors = {key: min(score[key] for score in scores) for key in ("rmse", "mape")}
        index = min(range(len(choices)), key=lambda i: max(scores[i][key] / floors[key] for key in floors))
        setting, validation_models[name] = choices[index]
        selected[name] = dict(config=setting, validation=scores[index])

    names = list(predictors)
    validation_matrix = np.column_stack([validation_models[name] for name in names])
    weights = dict(zip(names, blend_weights(validation_matrix, validation.target.to_numpy()).tolist(), strict=True))
    lock = dict(input_history="full_record", seeds=list(SEEDS), weights=weights, models=selected,
                validation_cells=data["val_cells"], test_cells=data["test_cells"], test_rows=len(meta["test"]))
    save_json(out / "record_smoothing_selection.json", lock)

    truth = meta["test"]
    checked_archive(data, truth)
    test = {name: physical_smooth(tables["test"], predict("test"), selected[name]["config"])
            for name, predict in predictors.items()}
    test["Blend"] = np.column_stack([test[name] for name in names]) @ np.array(list(weights.values()))
    scores = pd.DataFrame([dict(model=name, **metric(truth.assign(prediction=values))) for name, values in test.items()])
    scores.to_csv(out / "record_smoothing_comparison.csv", index=False)
    pd.concat([truth.assign(model=name, prediction=values) for name, values in test.items()], ignore_index=True).to_csv(
        out / "record_smoothing_predictions.csv", index=False)
    print(scores.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--runs", type=int, choices=range(1, 11), default=len(SEEDS))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--smooth-base-checkpoints", type=Path,
                        help="Fit whole-record smoothing on the archived Transformer checkpoints in this directory.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    with threadpool_limits(limits=3):
        if args.smooth_base_checkpoints:
            run_record_smoothing(args.smooth_base_checkpoints, args.out)
        else:
            run(torch.device(args.device), args.runs, args.epochs, args.out)


if __name__ == "__main__":
    main()
