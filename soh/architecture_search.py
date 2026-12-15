"""Select architectures on development batteries and refit fixed choices."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch

from soh.blend_selection import select_blend
from soh.constants import (
    BENCHMARK_THREADS,
    LIU_CHECKOUT,
    LIU_COMMIT,
    LIU_SNAPSHOT,
    PROJECT_ROOT,
    SOH_ARCHITECTURES,
    SOH_AUDIT_PREFIXES,
    SOH_FEATURE_SETS,
    SOH_MODES,
    SOH_SEARCH_MODES,
    SOH_SEARCH_EPOCHS,
    SOH_SEARCH_FOLDS,
    SOH_SEARCH_SEEDS,
    SOH_TABPFN,
    TABPFN_V3_CHECKPOINT,
    TABLE71_BLENDS_NAMES,
)
from soh.cycle_data import InputScaler, cohort_files, feature_matrix, read_sensors, targets, verify_commit, sha256
from soh.metrics import summarize
from soh.soh_models import fit_model, load_model, pinned_kan, predict_model, save_model


def assemble(sensors, mode, feature_set):
    return np.concatenate([feature_matrix(frame, mode, feature_set) for frame in sensors])


def choose_architecture(x, y, cells, mode, configs, args, device, kan):
    folds = list(GroupKFold(n_splits=SOH_SEARCH_FOLDS).split(x, groups=cells))
    predictions = {config.name: np.full((len(args.seeds), len(y)), np.nan) for config in configs}
    splits = []
    for fold, (train, valid) in enumerate(folds, 1):
        train_cells, valid_cells = sorted(set(cells[train])), sorted(set(cells[valid]))
        if not set(train_cells).isdisjoint(valid_cells):
            raise ValueError("A battery occurs in both train and validation")
        splits.append({"fold": fold, "train_cells": train_cells, "validation_cells": valid_cells})
        scaler = InputScaler.fit(x[train], mode)
        train_x, valid_x = scaler.transform(x[train]), scaler.transform(x[valid])
        for config in configs:
            # Ridge is deterministic. Its predictions serve as a fixed validation reference.
            for i, seed in enumerate(args.seeds[:1] if config.family == "ridge" else args.seeds):
                model = fit_model(config, train_x, y[train], cells[train], epochs=args.epochs,
                                  seed=seed, device=device, kan=kan, tabpfn_checkpoint=args.tabpfn_checkpoint)
                predictions[config.name][i, valid] = predict_model(model, valid_x)
            if config.family == "ridge":
                predictions[config.name][:, valid] = predictions[config.name][0, valid]
        print(f"{mode}: validation fold {fold}/{len(folds)}", flush=True)

    rows = []
    for config in configs:
        for seed, estimate in zip(args.seeds, predictions[config.name], strict=True):
            metrics, _ = summarize(cells, y, estimate)
            rows.append({"model": config.name, "seed": seed, **metrics})
    per_seed = pd.DataFrame(rows)
    score_columns = ["macro_rmse_pp", "macro_mape_pct"]
    ranking = per_seed.groupby("model")[score_columns].mean()
    baseline = ranking.loc["ridge"].clip(lower=1e-10)
    ranking["objective"] = ranking[score_columns].div(baseline).mean(axis=1)
    ranking = ranking.reset_index().sort_values(["objective", "model"], kind="stable")
    winner = next(config for config in configs if config.name == ranking.iloc[0].model)
    return winner, ranking, per_seed, splits, predictions


def save_scaler(scaler, folder):
    np.savez_compressed(folder / "scaler.npz", lower=scaler.lower, span=scaler.span, median=scaler.median)


def predict_csv(folder, csv_path, kan_source=None, tabpfn_checkpoint=None, *, blend=False):
    settings = json.loads((folder / "selection.json").read_bytes())
    mode = settings["mode"]
    with np.load(folder / "scaler.npz", allow_pickle=False) as arrays:
        scaler = InputScaler(arrays["lower"], arrays["span"], arrays["median"], mode)
    x = scaler.transform(feature_matrix(read_sensors(csv_path), mode, settings["feature_set"]))
    members = settings["blend"]["members"] if blend else {settings["model"]: {"weight": 1.0, **settings}}
    families = {member["architecture"]["family"] for member in members.values()}
    if "kan" in families and kan_source is None:
        raise ValueError("Pass kan_source for a saved KAN model")
    if "tabpfn" in families and (tabpfn_checkpoint is None
                                 or sha256(tabpfn_checkpoint) != settings["tabpfn_checkpoint_sha256"]):
        raise ValueError("Pass the same TabPFN checkpoint that was used for the search")
    kan = pinned_kan(kan_source) if "kan" in families else None
    estimate = np.zeros(len(x), dtype=float)
    for name, member in members.items():
        model_dir = folder if name == settings["model"] else folder / "members" / name
        model = load_model(model_dir, member, x.shape[1], kan, tabpfn_checkpoint)
        estimate += member["weight"] * predict_model(model, x).astype(float)
    return pd.DataFrame({"cycle": np.arange(len(x)), "soh": estimate})


def audit_prefixes(sensors, cell, feature_set):
    full_online = feature_matrix(sensors, "online", feature_set)
    full_offline = feature_matrix(sensors, "offline", feature_set)
    rows = []
    for fraction in SOH_AUDIT_PREFIXES:
        count = max(1, int(len(sensors) * fraction))
        prefix = sensors.iloc[:count]
        online = feature_matrix(prefix, "online", feature_set)
        if not np.array_equal(full_online[:count], online, equal_nan=True):
            raise ValueError(f"Online inputs change with a later cycle in {cell}")
        offline = feature_matrix(prefix, "offline", feature_set)
        changed = ~np.isclose(full_offline[:count], offline, rtol=0, atol=1e-7)
        end_cycle = count - 1
        rows.append({
            "cell": cell, "rows_full": len(sensors), "rows_observed": count, "prefix_fraction": fraction,
            "offline_sensor_rows_changed": int(changed[:, :-1].any(axis=1).sum()),
            "relative_age_rows_changed": int(changed[:, -1].sum()),
            "relative_age_on_prefix": end_cycle / max(end_cycle, 1),
            "relative_age_on_full": end_cycle / max(len(sensors) - 1, 1),
            "online_rows_changed": 0,
        })
    return rows


def run_group(label, source, output, args, configs, device, kan, *, cohort=None):
    train_paths, test_paths, nominal = cohort_files(label, source) if cohort is None else cohort
    train_names = [p.relative_to(source / "Data").as_posix() for p in train_paths]
    test_names = [p.relative_to(source / "Data").as_posix() for p in test_paths]
    if not set(train_names).isdisjoint(test_names):
        raise ValueError(f"Shared train/test battery in {label}")
    if args.audit_only:
        return [], [dict(group=label, **row) for path, cell in zip(test_paths, test_names, strict=True)
                    for row in audit_prefixes(read_sensors(path), cell, args.features)]

    train_sensors = [read_sensors(path) for path in train_paths]
    cells = np.repeat(train_names, [len(frame) for frame in train_sensors])
    y = targets(train_paths, nominal)
    if len(y) != len(cells):
        raise ValueError(f"Sensor and label counts differ in {label}")
    selected = {}
    references = {}
    blends = {}
    tabpfn_enabled = any(config.family == "tabpfn" for config in configs)
    for mode in {"both": SOH_MODES, "all": SOH_SEARCH_MODES}.get(args.mode, (args.mode,)):
        print(f"{label} / {mode}: selecting on development batteries", flush=True)
        folder = output / label / mode
        folder.mkdir(parents=True)
        x = assemble(train_sensors, mode, args.features)
        winner, ranking, per_seed, folds, oof = choose_architecture(x, y, cells, mode, configs, args, device, kan)
        ranking.to_csv(folder / "validation_ranking.csv", index=False)
        per_seed.to_csv(folder / "validation_by_seed.csv", index=False)
        settings = {
            "group": label, "mode": mode, "feature_set": args.features, "source_commit": LIU_COMMIT,
            "model": winner.name, "architecture": asdict(winner), "training_epochs": args.epochs,
            "validation_seeds": args.seeds, "refit_seed": args.seeds[0], "validation_folds": folds,
            "test_cells": test_names, "selection_objective": "Mean of macro RMSE and MAPE ratios to validation Ridge",
            "test_reference": "tabpfn" if tabpfn_enabled else None,
        }
        if args.blend:
            weights, blend_cost = select_blend(oof, y, cells, winner.name)
            settings["blend"] = {"validation_objective": blend_cost, "members": {
                config.name: {"weight": weights[config.name], "architecture": asdict(config)}
                for config in configs if config.name in weights
            }}
        if tabpfn_enabled:
            settings["tabpfn_checkpoint_sha256"] = args.tabpfn_digest
        (folder / "selection.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        scaler = InputScaler.fit(x, mode)
        train_x = scaler.transform(x)
        model = fit_model(winner, train_x, y, cells, epochs=args.epochs, seed=args.seeds[0], device=device,
                          kan=kan, tabpfn_checkpoint=args.tabpfn_checkpoint)
        save_model(model, folder)
        save_scaler(scaler, folder)
        selected[mode] = (winner.name, folder, scaler, model, float(ranking.iloc[0].objective))
        refitted = {winner.name: model}
        if args.blend:
            for config in configs:
                if config.name in weights and config.name != winner.name:
                    member = fit_model(config, train_x, y, cells, epochs=args.epochs, seed=args.seeds[0],
                                       device=device, kan=kan, tabpfn_checkpoint=args.tabpfn_checkpoint)
                    member_dir = folder / "members" / config.name
                    member_dir.mkdir(parents=True)
                    save_model(member, member_dir)
                    refitted[config.name] = member
            blends[mode] = (weights, refitted, blend_cost)
        if tabpfn_enabled and winner.family != "tabpfn" and not args.skip_test:
            reference = refitted.get("tabpfn")
            if reference is None:
                reference = fit_model(SOH_TABPFN, train_x, y, cells, epochs=args.epochs, seed=args.seeds[0],
                                      device=device, kan=None, tabpfn_checkpoint=args.tabpfn_checkpoint)
            cost = ranking.set_index("model").loc["tabpfn", "objective"]
            references[mode] = reference, float(cost)
        print(f"{label} / {mode}: selected {winner.name} before opening held-out CSVs", flush=True)

    if args.skip_test:
        return [], []
    test_sensors = [read_sensors(path) for path in test_paths]
    test_cells = np.repeat(test_names, [len(frame) for frame in test_sensors])
    test_cycles = np.concatenate([np.arange(len(frame)) for frame in test_sensors])
    test_inputs = {mode: scaler.transform(assemble(test_sensors, mode, args.features))
                   for mode, (_, _, scaler, _, _) in selected.items()}
    predictions = {mode: predict_model(model, test_inputs[mode])
                   for mode, (_, _, _, model, _) in selected.items()}
    reference_predictions = {mode: predict_model(model, test_inputs[mode])
                             for mode, (model, _) in references.items()}
    blend_predictions = {
        mode: sum(weights[name] * (predictions[mode] if name == selected[mode][0]
                                  else predict_model(models[name], test_inputs[mode])).astype(float)
                  for name in weights)
        for mode, (weights, models, _) in blends.items()
    }
    # Held-out capacity is opened only after all mode choices and predictions are fixed.
    truth = targets(test_paths, nominal)
    scores = []
    for mode, estimate in predictions.items():
        name, folder, _, _, objective = selected[mode]
        metrics, per_cell = summarize(test_cells, truth, estimate)
        per_cell.to_csv(folder / "test_by_cell.csv", index=False)
        pd.DataFrame({"cell": test_cells, "cycle": test_cycles, "target": truth, "prediction": estimate}).to_csv(
            folder / "test_predictions.csv", index=False,
        )
        scores.append(dict(group=label, mode=mode, role="selected", model=name, validation_objective=objective,
                           test_cells=len(test_names), **metrics))
        if mode in blend_predictions:
            weights, _, blend_cost = blends[mode]
            estimate = blend_predictions[mode]
            metrics, per_cell = summarize(test_cells, truth, estimate)
            per_cell.to_csv(folder / "blend_test_by_cell.csv", index=False)
            pd.DataFrame({"cell": test_cells, "cycle": test_cycles, "target": truth, "prediction": estimate}).to_csv(
                folder / "blend_test_predictions.csv", index=False,
            )
            scores.append(dict(group=label, mode=mode, role="blend", model=" + ".join(weights),
                               validation_objective=blend_cost, test_cells=len(test_names), **metrics))
    for mode, estimate in reference_predictions.items():
        folder = selected[mode][1]
        metrics, per_cell = summarize(test_cells, truth, estimate)
        per_cell.to_csv(folder / "tabpfn_reference_by_cell.csv", index=False)
        scores.append(dict(group=label, mode=mode, role="reference", model="tabpfn",
                           validation_objective=references[mode][1], test_cells=len(test_names), **metrics))
    audit = [dict(group=label, **row) for cell, frame in zip(test_names, test_sensors, strict=True)
             for row in audit_prefixes(frame, cell, args.features)]
    return scores, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=PROJECT_ROOT, help="Directory containing artifacts/")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--groups", nargs="+", choices=TABLE71_BLENDS_NAMES, default=TABLE71_BLENDS_NAMES)
    parser.add_argument("--mode", choices=("both", "all", *SOH_SEARCH_MODES), default="both")
    parser.add_argument("--blend", action="store_true", help="Select up to five blend members on development folds")
    parser.add_argument("--features", choices=SOH_FEATURE_SETS, default="raw")
    configs = (*SOH_ARCHITECTURES, SOH_TABPFN)
    parser.add_argument("--models", nargs="+", choices=[config.name for config in configs],
                        help="Restrict the grid. The validation Ridge baseline is always included.")
    parser.add_argument("--tabpfn-checkpoint", type=Path,
                        help=f"Enable TabPFN v3 using the local {TABPFN_V3_CHECKPOINT}")
    parser.add_argument("--seeds", nargs="+", type=int, default=SOH_SEARCH_SEEDS)
    parser.add_argument("--epochs", type=int, default=SOH_SEARCH_EPOCHS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--skip-test", action="store_true", help="Select and refit from development cells only")
    actions.add_argument("--audit-only", action="store_true", help="Check prefix invariance before fitting any model")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive epochs and distinct seeds.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    args.groups = list(dict.fromkeys(args.groups))
    args.tabpfn_digest = None
    if args.tabpfn_checkpoint:
        args.tabpfn_checkpoint = args.tabpfn_checkpoint.resolve()
        if not args.tabpfn_checkpoint.is_file() or args.tabpfn_checkpoint.name != TABPFN_V3_CHECKPOINT:
            parser.error(f"--tabpfn-checkpoint requires the local file {TABPFN_V3_CHECKPOINT}.")
        args.tabpfn_digest = sha256(args.tabpfn_checkpoint)
    if args.models and "tabpfn" in args.models and not args.tabpfn_checkpoint:
        parser.error("TabPFN requires --tabpfn-checkpoint.")
    cfg = tuple(config for config in configs if (config.family != "tabpfn" or args.tabpfn_checkpoint)
                and (args.models is None or config.name in {*args.models, "ridge"}))
    artifacts = args.workspace.resolve() / "artifacts"
    source = artifacts / LIU_CHECKOUT
    verify_commit(source, LIU_COMMIT)
    kan = None
    if not args.audit_only and any(config.family == "kan" for config in cfg):
        snapshot = artifacts / LIU_SNAPSHOT
        kan = pinned_kan(snapshot if snapshot.is_dir() else source)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    run = {"groups": args.groups, "mode": args.mode, "features": args.features, "seeds": args.seeds, "blend": args.blend,
           "epochs": args.epochs, "device": args.device, "source_commit": LIU_COMMIT,
           "grid": [asdict(config) | {"name": config.name} for config in cfg],
           "tabpfn_checkpoint_sha256": args.tabpfn_digest}
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    scores, audits = [], []
    torch.set_num_threads(BENCHMARK_THREADS)
    with threadpool_limits(limits=BENCHMARK_THREADS):
        for group in args.groups:
            rows, audit = run_group(group, source, output, args, cfg, torch.device(args.device), kan)
            scores.extend(rows)
            audits.extend(audit)
    if scores:
        summary = pd.DataFrame(scores)
        summary.to_csv(output / "summary.csv", index=False)
        print(summary.round(5).to_string(index=False))
    if audits:
        pd.DataFrame(audits).to_csv(output / "prefix_audit.csv", index=False)
