"""Battery-balanced residual MLP for the local versus pooled XJTU experiment."""

import numpy as np
import torch
from torch import nn


MAX_EPOCHS = 40
PATIENCE = 6


class ChargeMLP(nn.Module):
    def __init__(self, features, width=32):
        super().__init__()
        self.linear = nn.Linear(features, 1)
        self.nonlinear = nn.Sequential(
            nn.Linear(features, width), nn.SiLU(), nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1)
        )

    def forward(self, x):
        return (self.linear(x) + self.nonlinear(x)).squeeze(-1)


def _scale_inputs(x, y, cell_ids, query):
    rows = [np.flatnonzero(cell_ids == name) for name in np.unique(cell_ids)]
    # Weight cells equally even when their cycle counts differ.
    weight = np.zeros(len(y))
    for ids in rows:
        weight[ids] = 1. / len(ids)
    center = np.average(x, axis=0, weights=weight)
    scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=weight))
    scale[scale < 1e-6] = 1.
    mean = np.average(y, weights=weight)
    std = max(np.sqrt(np.average((y - mean) ** 2, weights=weight)), 1e-6)

    def inputs(a):
        return torch.as_tensor(np.clip((a - center) / scale, -8., 8.), dtype=torch.float32)

    train_x, query_x = inputs(x), inputs(query)
    train_y = torch.as_tensor((y - mean) / std, dtype=torch.float32)
    return train_x, train_y, query_x, rows, mean, std


def _train(inputs, seed, epochs, validation=None, width=32):
    train_x, train_y, query_x, rows, mean, std = inputs
    model = ChargeMLP(train_x.shape[1], width)
    optim = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    rng = np.random.default_rng(seed)
    per_cell = min(256, max(1, 4096 // len(rows)))
    best_loss, best_epoch = np.inf, 1
    if validation is not None:
        valid_y, valid_cells = validation
        _, inverse, counts = np.unique(valid_cells, return_inverse=True, return_counts=True)
    for epoch in range(1, epochs + 1):
        ids = np.concatenate([rng.choice(r, per_cell, replace=per_cell > len(r)) for r in rows])
        rng.shuffle(ids)
        for start in range(0, len(ids), 128):
            batch = ids[start:start + 128]
            loss = nn.functional.mse_loss(model(train_x[batch]), train_y[batch])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        if validation is not None:
            with torch.no_grad():
                error = model(query_x).numpy() * std + mean - valid_y
            rmse = np.sqrt(np.bincount(inverse, weights=error ** 2) / counts).mean()
            if rmse < best_loss - 1e-7:
                best_loss, best_epoch = rmse, epoch
            elif epoch - best_epoch >= PATIENCE:
                break
    if validation is not None:
        return best_epoch
    with torch.no_grad():
        return model(query_x).numpy().astype(float) * std + mean


def _validation_mask(cells, grouped_names, seed):
    rng = np.random.default_rng(seed)
    held = []
    for members in grouped_names:
        if len(members) >= 2:
            held.extend(rng.choice(members, max(1, len(members) // 5), replace=False))
    if not held:
        held = [rng.choice(np.unique(cells))]
    return np.isin(cells, held)


def predict_seeds(x, y, cells, query, seeds, *, width=32):
    """Choose epochs per seed, then refit with a common training-only scale."""
    x = np.asarray(x, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    cells = np.asarray(cells)
    if x.ndim != 2 or x.shape[1] < 6 or query.ndim != 2 or query.shape[1] != x.shape[1]:
        raise ValueError("Expected feature matrices with six trailing protocol indicators")
    if y.shape != (len(x),) or cells.shape != y.shape or len(np.unique(cells)) < 2:
        raise ValueError("At least two aligned training batteries are required for early stopping")
    if not all(np.isfinite(a).all() for a in (x, y, query)):
        raise ValueError("Non-finite training data or query features")

    cell_names, first, cell_index = np.unique(cells, return_index=True, return_inverse=True)
    # In the blind run, the regime in the cell ID is used only to stratify early stopping.
    regime = np.array([str(name).split("_battery-", 1)[0] for name in cell_names])
    grouped_names = [cell_names[regime == group] for group in np.unique(regime)]
    if not np.all(x[:, -6:] == x[first[cell_index], -6:]):
        raise ValueError("One cell cannot belong to several protocols")
    refit_inputs = _scale_inputs(x, y, cells, query)
    forecasts = {}
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            for seed in seeds:
                valid = _validation_mask(cells, grouped_names, seed)
                stop_inputs = _scale_inputs(x[~valid], y[~valid], cells[~valid], x[valid])
                torch.manual_seed(int(seed))
                best = _train(stop_inputs, seed, MAX_EPOCHS, validation=(y[valid], cells[valid]), width=width)
                torch.manual_seed(int(seed))
                forecasts[seed] = _train(refit_inputs, seed, best, width=width)
    finally:
        torch.set_num_threads(threads)
    return forecasts


def predict(x, y, cells, query, seed, *, width=32):
    return predict_seeds(x, y, cells, query, [seed], width=width)[seed]
