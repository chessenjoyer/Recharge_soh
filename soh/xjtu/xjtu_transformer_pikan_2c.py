"""Evaluate the ReCharge Transformer on the archived PIKAN XJTU-2C split."""

import argparse
from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from recharge_baseline.pikan_catboost import author_module
from soh.yohannes.xjtu_physics_matched import infer, train, windows
from soh.xjtu.xjtu_pikan_matched_upgrade import score
from soh.constants import (
    ARTIFACTS as ART,
    SOURCES_ROOT as PIKAN_SOURCE,
    XJTU_PIKAN_MATCHED_UPGRADE_DATA as DATA,
    XJTU_TRANSFORMER_PIKAN_2C_INPUT_SPLITS as INPUT_SPLITS,
    XJTU_TRANSFORMER_PIKAN_2C_MODELS as MODELS,
    XJTU_TRANSFORMER_PIKAN_2C_OUT as OUT,
)


def read_source(protocol):
    author_module()  # Verify the archived author snapshot and make its imports resolvable.
    for src in protocol["sources"]:
        if hashlib.sha256((PIKAN_SOURCE / src["path"]).read_bytes()).hexdigest() != src["sha256"]:
            raise ValueError(f"Author source changed: {src['path']}")
    spec = importlib.util.spec_from_file_location("pikan_loader_2c", PIKAN_SOURCE / "dataloader/dataloader.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reader = module.DF(SimpleNamespace(normalization_method="min-max"))

    pools = {}
    for name in ("train", "test"):
        pairs, features = [], []
        for cell in protocol[f"{name}_batteries"]:
            path = PIKAN_SOURCE / "Data/XJTU data" / f"2C_battery-{cell}.csv"
            normalized = reader.read_one_csv(path, 2.0).to_numpy(dtype=np.float32)
            raw = pd.read_csv(path)
            raw.insert(raw.shape[1] - 1, "cycle index", np.arange(len(raw)))
            cycle = reader.delete_3_sigma(raw)["cycle index"].to_numpy()
            if len(cycle) != len(normalized):
                raise ValueError(f"Cycle indexing differs for cell {cell}")
            features.append(normalized)
            pairs.append(pd.DataFrame(dict(cell=cell, cycle=cycle[:-1], next_cycle=cycle[1:])))
        pools[name] = (features, pd.concat(pairs, ignore_index=True))
    return pools


def prepare_inputs(pools, archived, protocol, device):
    pool_meta = pools["train"][1]
    indices = train_test_split(np.arange(len(pool_meta)), test_size=protocol["validation_fraction"],
                               random_state=protocol["pair_split_random_state"])
    split_indices = dict(zip(INPUT_SPLITS, [*indices, np.arange(len(pools["test"][1]))]))
    prepared = {length: {} for length in (1, 10)}
    for part in INPUT_SPLITS:
        profiles, meta = pools["test" if part == "test" else "train"]
        idx = split_indices[part]
        x1 = np.concatenate([rows[:-1, :-1] for rows in profiles])
        x2 = np.concatenate([rows[1:, :-1] for rows in profiles])
        y1 = np.concatenate([rows[:-1, -1:] for rows in profiles])
        y2 = np.concatenate([rows[1:, -1:] for rows in profiles])
        for column, values in (("x1", x1), ("x2", x2), ("y1", y1), ("y2", y2)):
            np.testing.assert_array_equal(values[idx], archived[f"{part}_{column}"])
        left_target = torch.from_numpy(y1[idx]).to(device)
        right_target = torch.from_numpy(y2[idx]).to(device)
        delta_root = np.sqrt(meta.next_cycle.to_numpy()[idx] + 1) - np.sqrt(meta.cycle.to_numpy()[idx] + 1)
        delta_root = torch.from_numpy(delta_root.astype(np.float32)).to(device)[:, None]
        for length in prepared:
            a, b = windows(x1, x2, meta.cell.to_numpy(), meta.cycle.to_numpy(), length, last_only=False)
            left = tuple(t[idx].to(device) for t in a)
            right = tuple(t[idx].to(device) for t in b)
            prepared[length]["valid" if part == "validation" else part] = (
                left, right, left_target, right_target, delta_root)

    train_pairs, val_pairs = (pool_meta.iloc[split_indices[part]] for part in ("train", "validation"))
    train_endpoints = set(zip(train_pairs.cell, train_pairs.cycle)) | set(zip(train_pairs.cell, train_pairs.next_cycle))
    overlapping_validation = sum(item in train_endpoints for item in zip(val_pairs.cell, val_pairs.cycle))
    return prepared, overlapping_validation


def archived_predictions(target, seeds):
    prediction = []
    for seed in seeds:
        folder = ART / f"pikan_fixed10_gpu/seed{seed}/group01"
        expected = np.load(folder / "true_label.npy", allow_pickle=False).ravel()
        np.testing.assert_array_equal(target, expected)
        prediction.append(np.load(folder / "pred_label.npy", allow_pickle=False).ravel())
    return prediction


def summarize(all_models, meta, target, seeds):
    by_run, by_cell, averaged, ensembles = [], [], [], []
    for name, predictions in all_models.items():
        report = []
        for seed, prediction in zip(seeds, predictions, strict=True):
            row = score(target, prediction)
            report.append(row)
            by_run.append(dict(model=name, seed=seed, **row))
            for cell, part in meta.groupby("cell", sort=False):
                ix = part.index
                by_cell.append(dict(model=name, seed=seed, cell=cell, n=len(ix), **score(target[ix], prediction[ix])))
        run_frame = pd.DataFrame(report)
        averaged.append(dict(model=name, runs=len(report), **run_frame.mean().to_dict(), rmse_sd=run_frame.rmse.std()))
        ensembles.append(dict(model=name, runs=len(report), **score(target, np.mean(predictions, axis=0))))

    results = pd.DataFrame(averaged).sort_values("rmse")
    results.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(ensembles).sort_values("rmse").to_csv(OUT / "metrics_ensembles.csv", index=False)
    pd.DataFrame(by_run).to_csv(OUT / "metrics_per_seed.csv", index=False)
    pd.DataFrame(by_cell).to_csv(OUT / "metrics_per_cell.csv", index=False)
    print(results.round(5).to_string(index=False), flush=True)


def check_medium(archive, scores_config, device):
    """Reuse the authors' forward and epoch routines with their Medium layer sizes."""
    source = author_module()
    source.device = str(device)
    batch_size = scores_config["batch_size"]
    datasets = {part: TensorDataset(*(torch.from_numpy(archive[f"{part}_{i}"]).to(device)
                                    for i in ("x1", "x2", "y1", "y2"))) for part in INPUT_SPLITS}

    class Medium(source.PIKAN_opt):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.solution_u = source.KAN([17, 34, 1]).to(device)
            self.dynamical_F = source.KAN([34, 17, 17, 1]).to(device)
            self.optimizer1 = torch.optim.Adam(self.solution_u.parameters(), lr=scores_config["warmup_lr"])
            self.optimizer2 = torch.optim.Adam(self.dynamical_F.parameters(), lr=scores_config["lr_F"])
            self.scheduler = source.LR_Scheduler(
                self.optimizer1, scores_config["warmup_epochs"], scores_config["warmup_lr"],
                scores_config["epochs"], scores_config["lr"], scores_config["final_lr"],
            )
            self.loss_func = torch.nn.MSELoss()
            self.relu = torch.nn.ReLU()
            self.alpha = scores_config["alpha_values"][0]
            self.beta = scores_config["beta_values"][0]

    base = OUT / "medium_fixed"
    base.mkdir(exist_ok=True)
    rows, predictions = [], []
    target = archive["test_y1"].ravel()
    for seed in scores_config["seeds"][:3]:
        torch.manual_seed(seed)
        loaders = {part: DataLoader(ds, batch_size=batch_size, shuffle=part != "test")
                   for part, ds in datasets.items()}
        model = Medium()
        best_loss, best_epoch, best_state = float("inf"), 0, None
        for epoch in range(1, scores_config["epochs"] + 1):
            model.train_one_epoch(epoch, loaders["train"])
            model.scheduler.step()
            validation_loss = model.Valid(loaders["validation"])
            if validation_loss < best_loss:
                best_loss, best_epoch = validation_loss, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.solution_u.state_dict().items()}
            if epoch - best_epoch >= scores_config["early_stop"]:
                break
        if best_state is None:
            raise ValueError(f"Medium did not produce a finite validation score for seed {seed}")
        model.solution_u.load_state_dict(best_state)
        reference, forecast = model.Test(loaders["test"])
        np.testing.assert_array_equal(reference.ravel(), target)
        predictions.append(forecast.ravel())
        row = dict(seed=seed, best_epoch=best_epoch, epochs=epoch, validation_rmse=100 * best_loss ** .5,
                   **score(target, forecast.ravel()))
        rows.append(row)
        torch.save(best_state, base / f"weights_{seed}.pth")
        np.savez_compressed(base / f"forecast_{seed}.npz", target=target, prediction=forecast.ravel())
        pd.DataFrame(rows).to_csv(base / "metrics_per_seed.csv", index=False)
        print(row, flush=True)
    ensemble = score(target, np.mean(predictions, axis=0))
    print("Medium ensemble", ensemble, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--medium-only", action="store_true", help="Run the separate fixed-loss Medium check")
    parser.add_argument("--epochs", type=int, default=135, help="Transformer training budget")
    args = parser.parse_args()
    global OUT
    if args.epochs != 135:
        OUT /= f"epochs_{args.epochs}"
    configs = {name: replace(config, epochs=args.epochs) for name, config in MODELS.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(2)
    source_protocol = json.loads((ART / "pikan_reference/data_protocol.json").read_text(encoding="utf-8"))
    run_protocol = json.loads((ART / "pikan_fixed10_gpu/protocol.json").read_text(encoding="utf-8"))
    data_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()
    if data_hash != run_protocol["data_sha256"]:
        raise ValueError("Archived PIKAN data checksum differs")
    seeds = run_protocol["config"]["seeds"]
    with np.load(DATA, allow_pickle=False) as archive:
        if args.medium_only:
            check_medium(archive, run_protocol["config"], device)
            return
        pools = read_source(source_protocol)
        inputs, overlap = prepare_inputs(pools, archive, source_protocol, device)
        target = archive["test_y1"].ravel()
    if len(target) != 732:
        raise ValueError("PIKAN reference test should contain 732 rows")
    all_models = {"PIKAN local reference": archived_predictions(target, seeds)}
    meta = pools["test"][1]
    meta.assign(target=target).to_csv(OUT / "test_manifest.csv", index=False)
    manifest = dict(
        upstream_commit=source_protocol["commit"], data_sha256=data_hash, seeds=seeds,
        train_batteries=source_protocol["train_batteries"], test_batteries=source_protocol["test_batteries"],
        train_pairs=len(inputs[1]["train"][2]), validation_rows=len(inputs[1]["valid"][2]), test_rows=len(target),
        shared_validation_endpoints=overlap,
        test_rows_by_cell={str(cell): int(count) for cell, count in meta.cell.value_counts(sort=False).items()},
        configs={name: asdict(config) for name, config in configs.items()},
        torch=str(torch.__version__), device=str(device),
    )
    manifest_path = OUT / "protocol.json"
    if manifest_path.exists() and manifest != json.loads(manifest_path.read_text(encoding="utf-8")):
        raise ValueError("Existing result directory does not match the requested protocol")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Verified 17 inputs and both endpoints for all archived pairs. Test rows by cell: {manifest['test_rows_by_cell']}",
          flush=True)
    by_seed = {}
    for name, config in configs.items():
        all_models[name] = []
        for seed in seeds:
            root = OUT / f"{name.replace(' ', '_')}_{seed}"
            root.mkdir(exist_ok=True)
            cached = root / "test_forecast.npz"
            if cached.is_file():
                with np.load(cached, allow_pickle=False) as existing:
                    np.testing.assert_array_equal(target, existing["target"])
                    forecast = existing["prediction"]
            else:
                predictor, weights, stats = train(config, seed, inputs[config.window], {}, device)
                torch.save(weights, root / "weights.pth")
                (root / "validation.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
                forecast = infer(predictor, inputs[config.window]["test"][0]).cpu().numpy().ravel()
                np.savez_compressed(cached, prediction=forecast, target=target)
            if forecast.shape != target.shape or not np.isfinite(forecast).all():
                raise ValueError(f"Invalid prediction for {name}, seed {seed}")
            all_models[name].append(forecast)
            by_seed[f"{name} seed {seed}"] = forecast
            print(f"Finished {name}, seed {seed}", flush=True)
    summarize(all_models, meta, target, seeds)
    meta.assign(target=target, **by_seed).to_csv(OUT / "test_predictions.csv", index=False)


if __name__ == "__main__":
    main()
