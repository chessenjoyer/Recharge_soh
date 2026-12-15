"""Fit the Wang, Zhao and Yohannes physics models on the same six Peng regimes."""

import argparse
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.xjtu_pooled.protocol import GROUPS, KEY, NOMINAL_AH, Protocol, flatten
from soh.constants import AUTHOR_REFIT_COMMITS, REPLAY_YOHANNES_COMMIT
from soh.cycle_data import verify_commit
from soh.peng.data import build_features, cell_rows, source_bounds, targets
from soh.peng.protocol import locked

MODELS = ("wang_pinn4soh", "zhao_pgkan", "yohannes_pi_ekan", "liu_pikan_paired")
EPOCHS, PATIENCE, PAIRS, BATCH = 200, 12, 512, 128
RESULTS = Path(__file__).parent / "results"


def load_model_factory(name, source):
    commit = {"wang_pinn4soh": AUTHOR_REFIT_COMMITS["wang"], "zhao_pgkan": AUTHOR_REFIT_COMMITS["pgkan"],
              "yohannes_pi_ekan": REPLAY_YOHANNES_COMMIT, "liu_pikan_paired": AUTHOR_REFIT_COMMITS["liu"]}[name]
    verify_commit(source, commit)
    sys.path.insert(0, str(source.resolve()))
    try:
        if name == "yohannes_pi_ekan":
            from main_pi_ekan import Config
            from model.pi_ekan import PIEKAN
            def create():
                args = Config()
                args.input_dim = 17
                args.kan_hidden_layers = [17, 20, 1]
                args.F_input_dim = 35
                args.device = "cpu"
                return PIEKAN(args)
        else:
            sources = {"wang_pinn4soh": ("Model.Model", "PINN"), "zhao_pgkan": ("Model.PGKAN", "PINN_PDE_Discovery"),
                       "liu_pikan_paired": ("Model.PIKAN_opt", "PIKAN_opt")}
            module_name, cls_name = sources[name]
            module = importlib.import_module(module_name)
            module.device = "cpu"
            cls = getattr(module, cls_name)
            def create():
                args = SimpleNamespace(epochs=EPOCHS, warmup_epochs=30, warmup_lr=.002, lr=.01,
                    final_lr=.0002, lr_F=.001, F_layers_num=3, F_hidden_dim=60, alpha=.7, beta=.2,
                    reg_method="L1", poly_order=2, device="cpu", save_folder=None, log_dir=None)
                model = cls(args)
                model.clear_logger()
                return model
    finally:
        sys.path.pop(0)
    return create, commit


def training_pairs(cells, seed):
    """Uniform battery allocation of real consecutive charge pairs, chosen without labels."""
    rng = np.random.default_rng(seed)
    slots, offset = [], 0
    for cell in cells:
        slots.append(rng.permutation(np.flatnonzero(np.diff(cell.rows) == 1) + offset))
        offset += len(cell.rows)
    turns = rng.permutation(len(slots))
    picked = []
    for j in range(max(map(len, slots))):
        for k in turns:
            if j < len(slots[k]):
                picked.append(slots[k][j])
                if len(picked) == PAIRS:
                    return np.array(picked)
    raise ValueError("Insufficient adjacent training charges")


def design(protocol, train, query, seed, *, pair_sampler=None):
    if {c.cell_id for c in train} & {c.cell_id for c in query}:
        raise ValueError("A query battery appears in the source")
    bounds = source_bounds(train)
    def features(cells):
        x = build_features(cells, *bounds, ("raw",), protocol.api, age_last=True)["raw"]
        return torch.tensor(x, dtype=torch.float32)
    x, q = features(train), features(query)
    y = torch.tensor(targets(train, NOMINAL_AH), dtype=torch.float32)[:, None]
    def at(pos):
        return x[pos], x[pos+1], y[pos], y[pos+1]
    if pair_sampler is None:
        return at(training_pairs(train, seed)), q
    return lambda epoch: at(pair_sampler(train, seed, epoch)), q


def fit(create, name, data, query, seed, epochs, monitor=None):
    torch.manual_seed(seed)
    model = create()
    rng = torch.Generator().manual_seed(seed)
    if name == "yohannes_pi_ekan":
        args = model.args
        optimizer = torch.optim.AdamW([
            {"params": model.solution_u.parameters(), "lr": args.lr},
            {"params": model.dynamical_F.parameters(), "lr": args.lr_F},
            {"params": [model.log_sigma_squared_data, model.log_sigma_squared_pde, model.log_sigma_squared_mono],
             "lr": args.sigma_lr, "weight_decay": 0.}], weight_decay=args.weight_decay)

    def forecast():
        with torch.inference_mode():
            return torch.cat([model.solution_u(b) for b in query.split(512)]).flatten().numpy()

    best_epoch, best_error = 0, np.inf
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_data = data(epoch) if callable(data) else data
        batches = torch.randperm(len(epoch_data[0]), generator=rng).split(BATCH)
        if name == "yohannes_pi_ekan":
            for ix in batches:
                a, b, y1, y2 = (v[ix] for v in epoch_data)
                pred, residual = model.compute_pde_residual(torch.cat([a, b]))
                u1, u2 = pred.chunk(2)
                mse = F.mse_loss(pred, torch.cat([y1, y2]))
                direction = F.relu((u2-u1)*(y1-y2)).mean()
                loss = model.compute_adaptive_loss(mse, residual.square().mean(), direction)[0]
                reg = model.solution_u.regularization_loss() + model.dynamical_F.regularization_loss()
                optimizer.zero_grad()
                (loss + args.kan_regularization_weight*reg).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip_norm)
                optimizer.step()
        else:
            model.train_one_epoch(epoch, (tuple(v[ix] for v in epoch_data) for ix in batches))
            model.scheduler.step()
        model.eval()
        if monitor is not None:
            y, inverse, counts = monitor
            err = float(100*np.sqrt(np.bincount(inverse, (forecast()-y)**2)/counts).mean())
            if not np.isfinite(err):
                raise ValueError(f"{name} produced non-finite inner validation errors")
            if err < best_error - .001:
                best_epoch, best_error = epoch, err
            if epoch - best_epoch >= PATIENCE:
                break
    return (best_epoch, epoch, best_error) if monitor is not None else forecast()


def evaluate(protocol, name, create, fold, seed, *, pair_sampler=None):
    dev, held = protocol.split(fold)
    source, query = flatten(dev), flatten(held)
    rng = np.random.default_rng(seed)
    stop_names = {str(c) for g in GROUPS for c in rng.choice(
        [v.cell_id for v in dev[g]], max(1, round(len(dev[g])*.2)), replace=False)}
    train = [c for c in source if c.cell_id not in stop_names]
    stop = [c for c in source if c.cell_id in stop_names]
    data, q = design(protocol, train, stop, seed, pair_sampler=pair_sampler)
    _, ids, counts = np.unique(cell_rows(stop)[0], return_inverse=True, return_counts=True)
    best, last, error = fit(create, name, data, q, seed, EPOCHS, (targets(stop, NOMINAL_AH), ids, counts))
    data, q = design(protocol, source, query, seed, pair_sampler=pair_sampler)
    predictions = fit(create, name, data, q, seed, best)
    if not np.isfinite(predictions).all():
        raise ValueError("Non-finite refit predictions")
    frame = protocol.rows(query).assign(target=targets(query, NOMINAL_AH))
    frame[name] = predictions
    return frame, dict(fold=fold, seed=seed, best_epoch=best, stopped_epoch=last, inner_rmse_pp=error,
        inner_stop=sorted(stop_names), source=sorted(c.cell_id for c in source),
        heldout=sorted(c.cell_id for c in query))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--source", type=Path, help="Override the upstream checkout")
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    name = args.model
    archives = args.artifacts.resolve()
    default_sources = dict(zip(MODELS, ("wang_pinn4soh_full", "pgkan", "upstream_pi_ekan", "upstream_pikan"), strict=True))
    create, commit = load_model_factory(name, args.source or archives / "article_sources" / default_sources[name])
    torch.set_num_threads(1)
    protocol = Protocol(archives)
    args.output.mkdir(parents=True, exist_ok=True)
    records, folds, tests = [], [], []
    for fold, seed in [*((k, 42) for k in range(3)), *((None, k) for k in range(5))]:
        frame, rec = evaluate(protocol, name, create, fold, seed)
        frame = frame.set_index(KEY, verify_integrity=True).sort_index()
        records.append(rec)
        print(f"{name} fold={fold} seed={seed} epochs={rec['best_epoch']}/{rec['stopped_epoch']}", flush=True)
        if fold is not None:
            folds.append(frame.assign(fold=fold))
            if fold == 2:
                pd.concat(folds, verify_integrity=True).sort_index().to_csv(args.output / f"{name}_validation.csv.gz")
        else:
            if not tests:
                tests.append(frame.target)
            pd.testing.assert_series_equal(tests[0], frame.target)
            tests.append(frame[name].rename(f"{name}__s{seed}"))
    pd.concat(tests, axis=1).to_csv(args.output / f"{name}_test.csv.gz")
    locked(args.output / f"{name}_protocol.json", dict(commit=commit, pairs=PAIRS, batch=BATCH,
        patience=PATIENCE, max_epochs=EPOCHS, seeds=list(range(5)), fits=records))


if __name__ == "__main__":
    main()
