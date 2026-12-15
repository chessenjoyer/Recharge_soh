"""Fit pooled causal capacity filters on battery-disjoint, cross-fitted anchors."""

import argparse
import json
from pathlib import Path

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import KEY, Protocol, flatten
from soh.constants import NeuralFilterConfig
from soh.peng.data import targets
from soh.peng.protocol import locked
from soh.xjtu.xjtu_rw_neural_filter import (CausalFilter, filter_loss, make_inputs, normalization,
                                             physics_pairs, predict, tensors)


OUT = Path(__file__).parent / "results"
BASE = "filter_catboost"
CONFIG = {
    "filter_data": NeuralFilterConfig(False, 0.),
    "filter_physics": NeuralFilterConfig(True, .08),
    "filter_recovery": NeuralFilterConfig(True, .08, .003),
}
EPOCHS, BATCHES, CHECK_EVERY, PATIENCE = 200, 8, 5, 15
SEEDS = tuple(range(5))


def anchor_design(x, y, ids, z):
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weight = 1. / counts[inverse]
    keep = [*range(17), *range(81, 87)]
    return x[:, keep], y, weight / weight.mean(), z[:, keep]


def fit_anchor(x, y, weights, query, seed, *, depth=5):
    tree = CatBoostRegressor(iterations=160, depth=depth, learning_rate=.055, l2_leaf_reg=4,
                             random_seed=seed, thread_count=2, verbose=False, allow_writing_files=False)
    tree.fit(x, y, sample_weight=weights)
    return tree.predict(query)


def anchor(protocol, source, query, seed, *, depth=5):
    features = anchor_design(*protocol.design(source, query, tagged=True))
    return fit_anchor(*features, seed, depth=depth)


def crossfit(protocol, cells, seed):
    parts = []
    for k in sorted({protocol.fold_of[c.cell_id] for c in cells}):
        source = [c for c in cells if protocol.fold_of[c.cell_id] != k]
        query = [c for c in cells if protocol.fold_of[c.cell_id] == k]
        pred = anchor(protocol, source, query, seed)
        parts.append(protocol.rows(query).assign(anchor=pred).set_index(KEY))
    expected = protocol.rows(cells).set_index(KEY).index
    result = pd.concat(parts, verify_integrity=True).loc[expected, "anchor"].to_numpy()
    if not np.isfinite(result).all() or len(result) != len(expected):
        raise ValueError("Missing out-of-fold CatBoost anchor")
    return result


def frame(protocol, cells, *, labels=False):
    rows = protocol.rows(cells)
    if labels:
        rows["target"] = targets(cells, 2.)
    return rows.assign(cycle=rows.original_row), np.concatenate([cell.X for cell in cells])


def fit_filter(cfg, fit, seed, limit, stop=None, *, hidden=(20, 12)):
    rows, raw, base = fit
    data = make_inputs(rows, raw, base)
    scale = normalization(data["signals"])
    inputs = tensors(data, scale, "cpu")
    y = torch.tensor(rows.target.to_numpy(), dtype=torch.float32)
    cycle = torch.tensor(rows.cycle.to_numpy())
    earlier, later = (torch.as_tensor(part) for part in physics_pairs(rows))
    torch.manual_seed(seed)
    net = CausalFilter(len(scale[0]), cfg, hidden=hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.0005)
    row_rng = torch.Generator().manual_seed(seed + 600)
    pair_rng = torch.Generator().manual_seed(seed + 800)
    if stop is not None:
        stop_rows, stop_raw, stop_base = stop
        stop_x = tensors(make_inputs(stop_rows, stop_raw, stop_base), scale, "cpu")
        _, group, counts = np.unique(stop_rows.cell, return_inverse=True, return_counts=True)
    best, error = 0, np.inf
    for epoch in range(1, limit + 1):
        order = torch.randperm(len(y), generator=row_rng)[:BATCHES * 256]
        for batch in order.split(256):
            opt.zero_grad(set_to_none=True)
            a = b = None
            if cfg.balance:
                pos = torch.randint(len(earlier), (192,), generator=pair_rng)
                a, b = earlier[pos], later[pos]
            filter_loss(net, cfg, inputs, y, cycle, batch, a, b).backward()
            opt.step()
        schedule.step()
        if stop is not None and epoch % CHECK_EVERY == 0:
            with torch.inference_mode():
                e = net(stop_x)[0].numpy() - stop_rows.target.to_numpy()
            rmse_pp = 100. * np.sqrt(np.bincount(group, weights=e**2) / counts).mean()
            if not np.isfinite(rmse_pp):
                raise ValueError("Invalid filter validation error")
            if rmse_pp < error - .001:
                best, error = epoch, rmse_pp
            if epoch - best >= PATIENCE:
                break
    return net.eval(), scale, best, epoch


def estimate(protocol, source, query, seed, log, split, *, hidden=(20, 12)):
    rng = np.random.default_rng(seed)
    held = {str(rng.choice([c.cell_id for c in source if protocol.group_of[c.cell_id] == group]))
            for group in protocol.rosters}
    inner = [c for c in source if c.cell_id not in held]
    stop = [c for c in source if c.cell_id in held]
    assert held.isdisjoint(c.cell_id for c in query)
    fit_stop = (*frame(protocol, inner, labels=True), crossfit(protocol, inner, seed))
    stop_data = (*frame(protocol, stop, labels=True), anchor(protocol, inner, stop, seed))
    inputs = crossfit(protocol, source, seed)
    base = anchor(protocol, source, query, seed)
    src = (*frame(protocol, source, labels=True), inputs)
    evaluation, b = frame(protocol, query)
    result = {BASE: base}
    for name, cfg in CONFIG.items():
        _, _, best, last = fit_filter(cfg, fit_stop, seed, EPOCHS, stop_data, hidden=hidden)
        net, scale, _, _ = fit_filter(cfg, src, seed, best, hidden=hidden)
        result[name] = predict(net, scale, evaluation, b, base, "cpu")[0]
        log.append(dict(split=split, seed=seed, model=name, stopping_cells=sorted(held),
                        fit_cells=sorted(c.cell_id for c in inner), best_epoch=best, stop_epoch=last))
    return evaluation[KEY].assign(**result).set_index(KEY).sort_index()


def generate(protocol, stage, out):
    log = []
    if stage == "select":
        pieces = []
        for fold in range(3):
            source, held = protocol.split(fold)
            held = flatten(held)
            pred = estimate(protocol, flatten(source), held, 42, log, f"fold{fold}")
            y = protocol.rows(held).assign(target=targets(held, 2.)).set_index(KEY)
            pieces.append(pred.join(y, validate="one_to_one").assign(fold=fold))
            print(f"Filter OOF {fold+1}/3", flush=True)
        table = pd.concat(pieces, verify_integrity=True).sort_index()
        locked(out / "filter_stopping_protocol.json", {
            "batteries": protocol.manifest(), "seeds": SEEDS, "validation_seed": 42,
            "epochs": EPOCHS, "max_batches_per_epoch": BATCHES, "models": list(CONFIG),
            "stopping": {"every": CHECK_EVERY, "patience_epochs": PATIENCE, "metric": "battery-macro RMSE",
                         "metric_delta_pp": .001, "holdout": "one inner source battery per regime"},
            "crossfit": "Within each outer training pool, each original Peng fold gets its own unseen predictions.",
        })
    else:
        manifest = json.loads((out / "filter_stopping_protocol.json").read_bytes())
        if manifest["batteries"] != protocol.manifest() or manifest["seeds"] != list(SEEDS):
            raise ValueError("Changed filter training protocol")
        source, held = protocol.split(None)
        source, held = flatten(source), flatten(held)
        parts = []
        for seed in SEEDS:
            parts.append(estimate(protocol, source, held, seed, log, "test").add_suffix(f"__s{seed}"))
            print(f"Filter test forecasts {seed+1}/5", flush=True)
        truth = protocol.rows(held).assign(target=targets(held, 2.)).set_index(KEY).sort_index()
        for pred in parts:
            pd.testing.assert_index_equal(pred.index, truth.index)
        table = pd.concat([truth, *parts], axis=1, verify_integrity=True)
    filename = "filters_validation.csv.gz" if stage == "select" else "filters_test.csv.gz"
    tmp = (out / filename).with_suffix(".tmp")
    table.to_csv(tmp, compression={"method": "gzip", "mtime": 0})
    tmp.replace(out / filename)
    locked(out / f"filter_{stage}_epochs.json", log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--stage", choices=("all", "select", "score"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=2):
        dataset = Protocol(args.artifacts)
        if args.stage in ("select", "all"):
            generate(dataset, "select", args.output)
        if args.stage in ("score", "all"):
            generate(dataset, "score", args.output)
