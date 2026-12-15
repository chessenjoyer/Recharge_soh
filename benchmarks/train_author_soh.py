"""Refit the published PINN4SOH, PIKAN or PGKAN with the authors' data loader."""

import argparse
import copy
from contextlib import chdir, contextmanager
import importlib
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from soh.constants import AUTHOR_REFIT_COMMITS, DEFAULT_SEED, LIU_XJTU, PGKAN_DATASETS, TABLE71_BLENDS_NAMES


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], encoding="utf-8").strip()


def checked_data(source, data_repo, author):
    if git(source, "rev-parse", "HEAD") != AUTHOR_REFIT_COMMITS[author]:
        raise ValueError(f"Checkout must be at {AUTHOR_REFIT_COMMITS[author]}")
    for repo in {source, data_repo}:
        if git(repo, "status", "--porcelain", "--untracked-files=no"):
            raise ValueError(f"Tracked files modified: {repo}")
    directory = "data" if (data_repo / "data").exists() else "Data"
    def blobs(repo, name):
        result = {}
        for entry in git(repo, "ls-tree", "-r", "HEAD", name).splitlines():
            metadata, path = entry.split("\t", 1)
            if path.endswith(".csv"):
                result[path.split("/", 1)[1]] = metadata.split()[-1]
        return result
    # On Windows either casing finds the directory, but git tree paths are case-sensitive.
    committed = "data" if git(data_repo, "ls-tree", "HEAD", "data") else "Data"
    expected = blobs(source, "Data" if author == "liu" else "data")
    if not expected or blobs(data_repo, committed) != expected:
        raise ValueError("Data checkout differs from the author's committed CSV files")
    if not (data_repo / directory).is_dir():
        raise ValueError(f"Missing CSV directory in {data_repo}")
    return data_repo / directory


def setup(author, group, device, folder):
    dataset = group.split("_")[0]
    if author in {"wang", "liu"}:
        prefix = "main_" if author == "wang" else "main_our_models_optimize_"
        entry = importlib.import_module(f"{prefix}{dataset}")
        core = importlib.import_module("Model.Model" if author == "wang" else "Model.PIKAN_opt")
        core.device = str(device)
        model_type = core.PINN if author == "wang" else core.PIKAN_opt
        loader = getattr(entry, "load_data" if dataset == "XJTU" else f"load_{dataset}_data")
        parser = entry.get_args
    else:
        entry = importlib.import_module("train_pgkan_pde")
        model_type = entry.PINN_PDE_Discovery
        loader = getattr(entry, f"load_{dataset.lower()}_data")
        parser = getattr(entry, f"get_{dataset.lower()}_args")
    with patch.object(sys, "argv", [sys.argv[0]]):
        args = parser()
    if author in {"wang", "liu"} and "_B" in group:
        index = int(group.split("_B")[1]) - 1
        args.batch = LIU_XJTU[index] if dataset == "XJTU" else index
        args.in_same_batch = True
    args.device = args.gpu = str(device)
    args.save_folder, args.log_dir = str(folder), "train.log"
    return model_type, loader, args


@contextmanager
def data_workdir(directory, root_name):
    if (directory.parent / root_name).is_dir():
        with chdir(directory.parent):
            yield
    else:
        # The sparse PGKAN checkout can use Liu's identical Data/ tree on case-sensitive systems.
        with TemporaryDirectory() as temp:
            (Path(temp) / root_name).symlink_to(directory, target_is_directory=True)
            with chdir(temp):
                yield


def read_protocol(loader, args, directory, author):
    data_module = importlib.import_module("dataloader.dataloader")
    # Liu stores labels on the loader's module-global device. Keep evaluation labels on CPU.
    if hasattr(data_module, "device"):
        data_module.device = "cpu"
    df = data_module.DF
    original = df.load_all_battery
    batches = []
    def capture(self, path_list, nominal_capacity):
        paths = [Path(p).resolve(strict=True) for p in path_list]
        batches.append((paths, nominal_capacity))
        return original(self, path_list, nominal_capacity)
    with data_workdir(directory, "Data" if author == "liu" else "data"), patch.object(df, "load_all_battery", capture):
        loaders = loader(args)
    if len(batches) != 2:
        raise ValueError("Expected one development and one test cohort")
    (development, dev_capacity), (held_out, capacity) = batches
    if set(development) & set(held_out):
        raise ValueError("Battery present in development and test")
    reader, manifest = df(args), []
    for path in held_out:
        raw = pd.read_csv(path)
        raw.insert(raw.shape[1] - 1, "cycle index", np.arange(len(raw)))
        rows = reader.delete_3_sigma(raw)
        manifest.append(pd.DataFrame({
            "cell": path.relative_to(directory).as_posix(),
            "cycle": rows["cycle index"].to_numpy()[:-1],
            "target": (rows.capacity.to_numpy()[:-1] / capacity).astype(np.float32),
        }))
    manifest = pd.concat(manifest, ignore_index=True)
    np.testing.assert_array_equal(manifest.target, loaders["test"].dataset.tensors[2].numpy().ravel())
    return loaders, manifest, [p.relative_to(directory).as_posix() for p in development], dev_capacity, capacity


def train(group, cli, source, directory):
    folder = cli.output.resolve() / cli.author / group / f"seed_{cli.seed}"
    folder.mkdir(parents=True, exist_ok=False)
    random.seed(cli.seed)
    np.random.seed(cli.seed)
    torch.manual_seed(cli.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model_type, loader, args = setup(cli.author, group, cli.device, folder)
    loaders, manifest, development, dev_capacity, capacity = read_protocol(loader, args, directory, cli.author)
    protocol = dict(author=cli.author, group=group, commit=git(source, "rev-parse", "HEAD"), seed=cli.seed,
                    torch_version=torch.__version__, torch_threads=torch.get_num_threads(),
                    device=cli.device, development_cells=development, test_cells=manifest.cell.unique().tolist(),
                    train_pairs=len(loaders["train"].dataset), valid_pairs=len(loaders["valid"].dataset),
                    test_pairs=len(manifest), development_nominal_capacity=dev_capacity,
                    test_nominal_capacity=capacity, settings=vars(args))
    (folder / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    model = model_type(args).to(cli.device)
    minimum, best_epoch, best = np.inf, 0, None
    start, history = time.monotonic(), []
    for epoch in range(1, args.epochs + 1):
        losses = model.train_one_epoch(epoch, loaders["train"])
        model.scheduler.step()
        val = model.Valid(loaders["valid"])
        if not np.isfinite([val, *losses]).all():
            raise ValueError(f"Nonfinite {cli.author} {group} epoch {epoch}")
        if val < minimum:
            minimum, best_epoch = val, epoch
            best = copy.deepcopy(model.solution_u.state_dict())
        history.append(dict(epoch=epoch, validation_mse=val, best_epoch=best_epoch))
        if epoch == 1 or epoch % 5 == 0:
            print(f"{cli.author} {group} epoch {epoch}/{args.epochs}, val MSE {val:.7g}, best {best_epoch}", flush=True)
            pd.DataFrame(history).to_csv(folder / "epochs.csv", index=False)
        if args.early_stop is not None and epoch - best_epoch > args.early_stop:
            break
    model.solution_u.load_state_dict(best)
    target, pred = model.Test(loaders["test"])
    np.testing.assert_array_equal(manifest.target, target.ravel())
    if not np.isfinite(pred).all() or (manifest.target <= 0).any():
        raise ValueError("Invalid targets/predictions for MAPE")
    manifest["prediction"] = pred.ravel()
    error = manifest.prediction.astype(float) - manifest.target
    by_cell = manifest.assign(square=error**2, ape=abs(error / manifest.target)).groupby("cell")
    rmse_pp = 100 * np.sqrt(by_cell.square.mean())
    mape_pct = 100 * by_cell.ape.mean()
    metrics = dict(author=cli.author, group=group, seed=cli.seed, epochs=epoch, best_epoch=best_epoch,
                   validation_mse=minimum, test_cells=len(rmse_pp), test_pairs=len(manifest),
                   macro_rmse_pp=rmse_pp.mean(), macro_mape_pct=mape_pct.mean(),
                   pooled_rmse_pp=100*np.sqrt((error**2).mean()),
                   pooled_mape_pct=100*abs(error/manifest.target).mean(), seconds=time.monotonic()-start)
    pd.DataFrame({"rmse_pp": rmse_pp, "mape_pct": mape_pct}).to_csv(folder / "per_cell.csv")
    pd.DataFrame(history).to_csv(folder / "epochs.csv", index=False)
    manifest.to_csv(folder / "predictions.csv.gz", index=False)
    torch.save(best, folder / "solution.pt")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    model.clear_logger()
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", required=True, choices=AUTHOR_REFIT_COMMITS)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data-checkout", type=Path, help="Optional checkout with identical committed CSV blobs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=("cpu", "cuda"))
    cli = parser.parse_args()
    groups = PGKAN_DATASETS if cli.author == "pgkan" else TABLE71_BLENDS_NAMES
    if cli.groups and (set(cli.groups) - set(groups) or len(set(cli.groups)) != len(cli.groups)):
        parser.error(f"Select distinct groups from {groups}")
    if cli.threads < 1 or (cli.device == "cuda" and not torch.cuda.is_available()):
        parser.error("A positive thread count and an available device are required")
    source = cli.source.resolve()
    directory = checked_data(source, (cli.data_checkout or cli.source).resolve(), cli.author)
    sys.path.insert(0, str(source))
    torch.set_num_threads(cli.threads)
    for group in cli.groups or groups:
        train(group, cli, source, directory)


if __name__ == "__main__":
    main()
