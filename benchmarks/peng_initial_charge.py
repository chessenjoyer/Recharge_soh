"""XJTU-2C: compare two attention heads at the 0.1 Ah observation point of Li et al."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from soh.metrics import summarize
from soh.peng.data import (article_archive, author_api, cell_rows, read_cells, source_folds,
                           split_paths, targets, training_context)
from soh.peng.initial_charge import extract_curves


class InitialChargeNet(nn.Module):
    """The optional gate scales queries and keys using differences between adjacent tokens."""

    def __init__(self, use_derivative, width=16):
        super().__init__()
        self.embed = nn.Linear(4, width)
        self.qkv = nn.Linear(width, 3 * width)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 16), nn.GELU(),
                                  nn.Linear(16, 1))
        self.gate = nn.Linear(width, 2 * width) if use_derivative else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, signals):
        q_axis = torch.linspace(0, 1, signals.shape[1], device=signals.device)
        position = q_axis.expand(len(signals), -1).unsqueeze(-1)
        tokens = self.embed(torch.cat((signals, position), dim=-1))
        query, key, value = self.qkv(tokens).chunk(3, dim=-1)
        if self.gate is not None:
            derivative = torch.diff(tokens, dim=1, prepend=tokens[:, :1]) * (signals.shape[1] - 1)
            q_scale, k_scale = self.gate(derivative).tanh().chunk(2, dim=-1)
            query, key = query * (1 + q_scale), key * (1 + k_scale)
        scores = query @ key.transpose(1, 2) / query.shape[-1] ** 0.5
        pooled = (tokens + scores.softmax(dim=-1) @ value).mean(dim=1)
        return self.head(pooled).squeeze(-1)


def train(x, y, query, derivative, seed, checkpoints):
    torch.manual_seed(seed)
    model = InitialChargeNet(derivative)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    rng = torch.Generator().manual_seed(seed)
    center = x.mean(axis=(0, 1))
    spread = x.std(axis=(0, 1)).clip(min=1e-5)
    x = torch.from_numpy((x - center) / spread)
    query = torch.from_numpy((query - center) / spread)
    y_mean, y_std = y.mean(), max(y.std(), 1e-6)
    y = torch.as_tensor((y - y_mean) / y_std, dtype=torch.float32)
    for epoch in range(1, max(checkpoints) + 1):
        model.train()
        for indices in torch.randperm(len(x), generator=rng).split(128):
            optimizer.zero_grad()
            loss = (model(x[indices]) - y[indices]).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if epoch in checkpoints:
            model.eval()
            with torch.no_grad():
                estimate = torch.cat([model(batch) for batch in query.split(256)]).numpy()
            yield epoch, estimate * y_std + y_mean


def run(args):
    if not args.cache.exists():
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        extract_curves(args.archive, args.alignment, args.cache)
    with np.load(args.cache, allow_pickle=False) as cache:
        traces = cache["signals"]
        keys = pd.MultiIndex.from_arrays([cache["cell"], cache["original_row"]])
    if not keys.is_unique or traces.shape != (len(keys), 24, 3) or not np.isfinite(traces).all():
        raise ValueError("Invalid cached charge curves")

    def signals(cells):
        requested = pd.MultiIndex.from_arrays(cell_rows(cells))
        idx = keys.get_indexer(requested)
        if (idx < 0).any():
            raise ValueError("Missing source or held-out raw curves")
        return traces[idx]

    files = args.artifacts / "article_sources"
    author_source = files / "peng_srl_soh"
    api = author_api(author_source.resolve())
    roster = article_archive(author_source)[0]["XJTU-2C"]
    source_paths, held_paths = split_paths(files / "wang_pinn4soh_full/data", "XJTU", "2C", roster, api)
    source = read_cells(source_paths, roster, api)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    checkpoints = (8, 16, 24)
    candidates = ("attention", "derivative_attention")
    valid, validation_predictions = [], []
    for fold, (development, validation) in enumerate(source_folds(source)):
        y = targets(development, 2.0)
        idx, _ = training_context(api, y, 0)
        truth = targets(validation, 2.0)
        for model in candidates:
            for epoch, estimate in train(signals(development)[idx], y[idx], signals(validation),
                                         model == "derivative_attention", 0, checkpoints):
                stats, _ = summarize(cell_rows(validation)[0], truth, estimate)
                valid.append(dict(model=model, epoch=epoch, fold=fold, **stats))
                ids, rows = cell_rows(validation)
                validation_predictions.append(pd.DataFrame(dict(model=model, epoch=epoch, fold=fold,
                    cell=ids, original_row=rows, prediction=estimate)))
    frame = pd.DataFrame(valid)
    frame.to_csv(output / "validation.csv", index=False)
    mean = frame.groupby(["model", "epoch"]).macro_rmse_pp.mean()
    epochs = {name: int(mean.loc[name].idxmin()) for name in candidates}
    selected = min(epochs, key=lambda name: mean[name, epochs[name]])
    print("Epochs chosen on three source-battery folds:", epochs, flush=True)
    (output / "selection.json").write_text(json.dumps(dict(epochs=epochs, selected=selected), indent=2),
                                           encoding="utf-8")
    saved = pd.concat(validation_predictions, ignore_index=True)
    saved[saved.epoch.eq(saved.model.map(epochs))].to_csv(output / "oof_predictions.csv.gz", index=False)

    heldout = read_cells(held_paths, roster, api)
    y = targets(source, 2.0)
    contexts = json.loads((args.artifacts / "soh_peng_full_20261201/XJTU-2C/contexts.json").read_bytes())
    all_scores, by_cell, predictions = [], [], []
    for seed in range(5):
        idx, _ = training_context(api, y, seed, contexts[str(seed)])
        for model in candidates:
            _, prediction = next(train(signals(source)[idx], y[idx], signals(heldout),
                                       model == "derivative_attention", seed, [epochs[model]]))
            stats, per_cell = summarize(cell_rows(heldout)[0], targets(heldout, 2.0), prediction)
            all_scores.append(dict(model=model, seed=seed, **stats))
            by_cell.append(per_cell.assign(seed=seed, model=model))
            ids, rows = cell_rows(heldout)
            predictions.append(pd.DataFrame(dict(model=model, seed=seed, cell=ids, original_row=rows,
                                                 prediction=prediction)))
    scores = pd.DataFrame(all_scores)
    scores.to_csv(output / "test_by_seed.csv", index=False)
    pd.concat(by_cell, ignore_index=True).to_csv(output / "test_by_cell.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "test_predictions.csv.gz", index=False)
    print(scores.groupby("model")[["macro_rmse_pp", "macro_mape_pct"]].median().to_string())
    print("Observed threshold seconds, min/median/max:", np.quantile(signals(heldout)[:, -1, 2], [0, .5, 1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="XJTU Battery Dataset.zip with MATLAB cycles")
    parser.add_argument("--artifacts", required=True, type=Path, help="ReCharge source/checkpoint root")
    parser.add_argument("--cache", required=True, type=Path, help="Local prefix input cache (.npz)")
    parser.add_argument("--output", type=Path, default=Path("processed_results/peng_initial_charge"))
    parser.add_argument("--alignment", type=Path, default=Path(
        "processed_results/neural_benchmark/b1_charge_curves/charge_alignment.csv.gz"))
    run(parser.parse_args())
