"""Train the pinned upstream PI-EKAN architecture, objective and optimizers from scratch."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.constants import ARTIFACTS, PROCESSED_RESULTS, REPLAY_YOHANNES_COMMIT, YOHANNES_CHECKOUT
from soh.cycle_data import verify_commit
from soh.yohannes.chemistry_data import FOLDERS, PUBLISHED_WINDOW
from soh.yohannes.chemistry_models import scores


def fit(group, author, artifacts, device, seed, window=PUBLISHED_WINDOW):
    sys.path.insert(0, str(author.resolve()))
    from dataloader import dataloader as loader
    from main_pi_ekan import get_config
    from util.training import PIEKANTrainer
    from util.util import set_seed

    folder = artifacts / group
    folder.mkdir(parents=True, exist_ok=True)
    args = get_config()
    args.device = device
    # The Stanford published run uses 512 in its log; the seven others use 256.
    args.batch_size = 512 if group == "Stanford" else 256
    conf = loader.get_dataset_config(group, dataset_dir=author / "DataSet" / FOLDERS[group] / window)
    torch.set_num_threads(1)
    set_seed(seed)
    start = perf_counter()
    with threadpool_limits(limits=1), (folder / "training.log").open("w", encoding="utf8") as log, redirect_stdout(log):
        data = loader.load_dataset(args, conf)
        args.iter_per_epoch = data["iter_per_epoch"]
        trainer = PIEKANTrainer(args, seed=seed)
        # Upstream saves/restores its best state only if a monitoring loader is supplied.
        # Use validation again there. Read the true test set once, after restoring the best epoch.
        import logging
        writer = logging.StreamHandler(log)
        trainer.logger.handlers = [writer]
        trainer.comp_tracker.start_experiment()
        trainer.Train(data["train"], data["valid"], data["valid"])
        best = trainer.best_model
        if best is None:
            raise RuntimeError(f"{group}: no valid checkpoint")
        y, pred = trainer.Test(data["test"])
        pred, y = pred.ravel(), y.ravel()
        torch.save(best["solution_u"], folder / "solution_u.pth")
        row = dict(dataset=group, seed=seed, device=device, batch=args.batch_size, max_epochs=args.epochs,
                   epochs=len(trainer.validation_losses), best_epoch=best["epoch"], patience=args.early_stop,
                   val_mse=best["mse"], seconds=perf_counter() - start, rows=len(y), **scores(y, pred))
        (folder / "result.json").write_text(json.dumps(row, indent=2), encoding="utf8")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, default=YOHANNES_CHECKOUT)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS / "yohannes_author_refit")
    parser.add_argument("--out", type=Path, default=PROCESSED_RESULTS / "yohannes_chemistries/author_refit.csv")
    parser.add_argument("--datasets", nargs="+", choices=FOLDERS, default=list(FOLDERS))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    verify_commit(args.author, REPLAY_YOHANNES_COMMIT)
    if args.jobs < 1 or (args.device == "cuda" and args.jobs != 1):
        parser.error("Use at least one job, or exactly one for CUDA.")
    # Longest dataset first, so short CPU runs can proceed alongside it.
    groups = sorted(args.datasets, key=lambda g: sum(p.stat().st_size for p in
                    (args.author / "DataSet" / FOLDERS[g] / "PS-BO Window Selected").glob("*.csv")), reverse=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(fit, g, args.author, args.artifacts, args.device, args.seed) for g in groups]
        rows = [future.result() for future in futures]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("dataset").to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
