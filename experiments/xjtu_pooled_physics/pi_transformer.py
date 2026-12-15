"""Compare the ReCharge Transformer on XJTU with and without diffusion and direction penalties."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import KEY, NOMINAL_AH, Protocol, flatten
from experiments.xjtu_pooled_physics.recharge_models import OUTPUT, inner_split, tagged_cells
from soh.peng.data import cell_rows, source_bounds, targets, training_context
from soh.yohannes.xjtu_physics_matched import CausalTransformer, infer


WINDOW, WIDTH, HEADS = 10, 24, 4
EPOCHS, PATIENCE, BATCH, LR = 200, 15, 256, .002
MODELS = {"transformer_no_physics": 0., "pi_transformer": 1.}


def windows(cells, bounds):
    """Use up to 10 charges from the same cell, ending at the current charge.

    Each token contains 16 charge features, six regime indicators and the CSV
    row number divided by 200. Scaling bounds come from the training cells.
    """
    features, masks = [], []
    low, span = bounds
    for cell in cells:
        if (np.diff(cell.rows) <= 0).any():
            raise ValueError(f"Unordered cycles in {cell.cell_id}")
        values = np.column_stack((2 * (cell.X - low) / span - 1, cell.rows / 200.))
        idx = np.arange(len(values))[:, None] - np.arange(WINDOW - 1, -1, -1)
        mask = idx >= 0
        x = values[np.maximum(idx, 0)]
        x[~mask] = 0.
        features.append(x.astype("float32"))
        masks.append(mask)
    return tuple(torch.from_numpy(np.concatenate(a)) for a in (features, masks))


def pairs(ids, rows, selected):
    selected = np.sort(selected)
    left, right = selected[:-1], selected[1:]
    valid = ids[left] == ids[right]
    left, right = left[valid], right[valid]
    if not len(left) or np.any(rows[right] <= rows[left]):
        raise ValueError("Invalid training pairs")
    # Unlabeled cycles can separate two successive labels in the original CSV.
    delta = np.sqrt(1. + rows[right]) - np.sqrt(1. + rows[left])
    return torch.as_tensor(left), torch.as_tensor(right), torch.as_tensor(delta, dtype=torch.float32)


def fit(train_x, train_y, train_pairs, query_x, seed, weight, epochs, validation=None, *, width=WIDTH):
    torch.manual_seed(seed)
    model = CausalTransformer(WINDOW, width, HEADS, train_x[0].shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    rng = torch.Generator().manual_seed(seed)
    left, right, delta = train_pairs
    y = torch.as_tensor(train_y, dtype=torch.float32)
    # Least-squares SoH loss per unit of sqrt(row + 1), fitted on training pairs.
    rate = (torch.sum((y[left] - y[right]) * delta) / delta.square().sum()).clamp_min(0.)
    best, best_score = 0, np.inf
    for epoch in range(1, epochs + 1):
        model.train()
        # Keep the 200-epoch learning-rate schedule even when the refit stops early.
        phase = np.pi * max(epoch - 5, 0) / (EPOCHS - 5)
        optimizer.param_groups[0]["lr"] = LR * min(epoch / 5, 1.) * (.1 + .9 * (1 + np.cos(phase)) / 2)
        for batch in torch.randperm(len(left), generator=rng).split(BATCH):
            i, j = left[batch], right[batch]
            ix = torch.cat((i, j))
            pred = model(*(a[ix] for a in train_x)).flatten()
            loss = F.mse_loss(pred, y[ix])
            if weight:
                u, v = pred.chunk(2)
                direction = F.relu((v - u) * (y[i] - y[j])).mean()
                diffusion = (v - u + rate * delta[batch]).square().mean()
                loss = loss + weight * (diffusion + direction)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        if validation is not None:
            target, cell_indices, counts = validation
            pred = infer(model, query_x).numpy().ravel()
            score = np.sqrt(np.bincount(cell_indices, (pred - target)**2) / counts).mean()
            if not np.isfinite(score):
                raise ValueError("Non-finite stopping metric")
            if score < best_score:
                best, best_score = epoch, score
            if epoch - best >= PATIENCE:
                break
    if validation is not None:
        return best, epoch, float(rate)
    return infer(model, query_x).numpy().ravel(), epoch, float(rate)


def train_split(protocol, raw_source, raw_query, seed, label, audit, *, full_labels=False, width=WIDTH):
    source = tagged_cells(protocol, flatten(raw_source))
    query = tagged_cells(protocol, flatten(raw_query))
    ids, rows = cell_rows(source)
    if set(ids) & {c.cell_id for c in query}:
        raise ValueError("Overlapping train and query batteries")
    y = targets(source, NOMINAL_AH)
    selected = np.arange(len(y)) if full_labels else np.sort(training_context(protocol.api, y, seed)[0])
    inner, stop = inner_split(protocol, source, seed)
    held = np.isin(ids, [c.cell_id for c in stop])
    allowed = np.isin(np.arange(len(y)), selected)
    inner_used, stop_used = np.flatnonzero(allowed[~held]), np.flatnonzero(allowed[held])
    _, cell_codes, counts = np.unique(ids[held][stop_used], return_inverse=True, return_counts=True)
    if len(counts) != len(stop) or len(np.unique(ids[~held][inner_used])) != len(inner):
        raise ValueError("Empty training battery")
    bounds = source_bounds(inner)
    inner_x = windows(inner, bounds)
    stop_x = tuple(x[stop_used] for x in windows(stop, bounds))
    inner_pairs = pairs(ids[~held], rows[~held], inner_used)
    bounds = source_bounds(source)
    train_x, query_x = windows(source, bounds), windows(query, bounds)
    train_pairs = pairs(ids, rows, selected)
    forecasts = {}
    for name, strength in MODELS.items():
        best, stopped, inner_rate = fit(inner_x, y[~held], inner_pairs, stop_x, seed, strength, EPOCHS,
                                        validation=(y[held][stop_used], cell_codes, counts), width=width)
        forecasts[name], _, rate = fit(train_x, y, train_pairs, query_x, seed, strength, best, width=width)
        if not np.isfinite(forecasts[name]).all():
            raise ValueError(f"Non-finite estimates for {name}")
        audit.append(dict(split=label, seed=seed, model=name, inner_rate=inner_rate, train_rate=rate,
                          inner_pairs=len(inner_pairs[0]), train_pairs=len(train_pairs[0]),
                          selected_rows=len(selected), stopping_rows=len(stop_used),
                          best_epoch=best, stop_epoch=stopped))
    print(f"{label} seed={seed}, best epochs={[r['best_epoch'] for r in audit[-2:]]}", flush=True)
    return protocol.rows(query).set_index(KEY, verify_integrity=True).assign(**forecasts)


def run(artifacts, output):
    protocol = Protocol(artifacts)
    output.mkdir(parents=True, exist_ok=True)
    audit, valid, tests = [], [], []
    for k in range(3):
        source, query = protocol.split(k)
        p = train_split(protocol, source, query, 42, f"fold{k}", audit)
        valid.append(p.assign(fold=k, target=targets(flatten(query), NOMINAL_AH)))
    compression = dict(method="gzip", mtime=0)
    oof = pd.concat(valid, verify_integrity=True).sort_index()
    np.testing.assert_array_equal(oof.fold, oof.index.get_level_values("cell").map(protocol.fold_of))
    oof.to_csv(output / "transformer_validation.csv.gz", compression=compression)
    source, query = protocol.split(None)
    for seed in range(5):
        p = train_split(protocol, source, query, seed, "test", audit)
        tests.append(p.add_suffix(f"__s{seed}").sort_index())
    truth = protocol.rows(flatten(query)).assign(target=targets(flatten(query), NOMINAL_AH)).set_index(KEY).sort_index()
    for p in tests:
        pd.testing.assert_index_equal(truth.index, p.index)
    pd.concat([truth, *tests], axis=1, verify_integrity=True).to_csv(output / "transformer_test.csv.gz", compression=compression)
    pd.DataFrame(audit).to_csv(output / "transformer_epochs.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(2):
        run(args.artifacts.resolve(), args.output)
