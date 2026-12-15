"""Causal windows, neural regressors and validation search for a parameter budget."""

from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch import nn

from soh.blend_selection import cell_bagged_weights
from soh.constants import SOH_SEARCH_BATCH_SIZE, SOH_SEARCH_LR, SoHArchitecture
from soh.metrics import summarize
from soh.soh_models import battery_weights, fit_model, predict_model


EPOCHS = 35
WINDOW = 10
FAMILIES = ("lstm", "gru", "transformer", "kan", "kan_pi")
START = 20_000


class WindowFold(NamedTuple):
    train_windows: np.ndarray
    target: np.ndarray
    cells: np.ndarray
    cycles: np.ndarray
    context_indices: np.ndarray
    query_windows: np.ndarray


def trailing_windows(x, cell_ids):
    # Repeat the first available observation for short prefixes, independently per cell.
    rows = np.arange(len(x))
    starts = np.r_[True, cell_ids[1:] != cell_ids[:-1]]
    first = np.maximum.accumulate(np.where(starts, rows, 0))
    indices = np.maximum(first[:, None], rows[:, None] - np.arange(WINDOW - 1, -1, -1))
    return x[indices]


class SequenceRegressor(nn.Module):
    def __init__(self, family, features, width):
        super().__init__()
        self.project = nn.Identity()
        if family == "transformer":
            self.project = nn.Linear(features, width)
            self.position = nn.Parameter(torch.zeros(WINDOW, width))
            nn.init.normal_(self.position, std=.02)
            self.encoder = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=.1, batch_first=True)
        else:
            self.position = None
            recurrent = {"lstm": nn.LSTM, "gru": nn.GRU}[family]
            self.encoder = recurrent(features, width, batch_first=True)
        self.output = nn.Linear(width, 1)
        nn.init.normal_(self.output.weight, std=.01)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        if self.position is None:
            sequence, _ = self.encoder(x)
        else:
            # Only the last token is read. Every token is at or before the prediction time.
            sequence = self.encoder(self.project(x) + self.position)
        return 1 + self.output(sequence[:, -1]).squeeze(-1)


def fit_sequence(family, width, x, y, cells, indices, query, device, seed):
    torch.manual_seed(seed)
    network = SequenceRegressor(family, x.shape[-1], width).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=SOH_SEARCH_LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    generator = torch.Generator(device=device).manual_seed(seed)
    values, labels, weights = [torch.as_tensor(a, device=device, dtype=torch.float32)
                               for a in (x[indices], y[indices], battery_weights(cells[indices]))]
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(labels), device=device, generator=generator).split(SOH_SEARCH_BATCH_SIZE):
            loss = (weights[batch] * (network(values[batch]) - labels[batch]).square()).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.)
            optimizer.step()
        schedule.step()
    network.eval()
    with torch.inference_mode():
        prediction = np.concatenate([network(torch.as_tensor(query[i:i+512], dtype=torch.float32, device=device)).cpu().numpy()
                                     for i in range(0, len(query), 512)])
    return prediction, sum(p.numel() for p in network.parameters())


def indices_for_context(y, seed=0):
    rows = np.flatnonzero(np.isfinite(y) & (y > 0))
    if len(rows) > 2048:
        rows = np.sort(np.random.default_rng(seed).choice(rows, 2048, replace=False))
    return rows


def parameter_count(family, width, features):
    if family in ("lstm", "gru"):
        gates = 4 if family == "lstm" else 3
        return gates * width * (features + width + 2) + width + 1
    if family == "transformer":
        return 8 * width**2 + (features + WINDOW + 13) * width + 1
    inputs = WINDOW * features
    physics = (2 * inputs + 1) * width if family == "kan_pi" else 0
    return 10 * (inputs * width + width**2 + width + physics)


def closest_width(family, budget, features):
    step = 4 if family == "transformer" else 1
    width = step
    while parameter_count(family, width, features) < budget:
        width += step
    neighbours = (width, max(step, width - step))
    return min(neighbours, key=lambda w: abs(parameter_count(family, w, features) - budget))


def fit_window_model(family, width, fold, kan, device, seed):
    x, y, ids, cycles, indices, q = fold
    if family in ("kan", "kan_pi"):
        pi = family == "kan_pi"
        arch = SoHArchitecture("kan", width, 2, .03 if pi else 0., .3 if pi else 0.)
        model = fit_model(arch, x[indices].reshape(len(indices), -1), y[indices], ids[indices], cycles=cycles[indices],
                          epochs=EPOCHS, seed=seed, device=device, kan=kan)
        forecast = predict_model(model, q.reshape(len(q), -1))
        count = sum(p.numel() for p in model.parameters())
    else:
        forecast, count = fit_sequence(family, width, x, y, ids, indices, q, device, seed)
    if count != parameter_count(family, width, x.shape[-1]):
        raise ValueError(f"Parameter count mismatch for {family}: {count}")
    return forecast


def search_widths(folds, ids, y, kan, *, output_dir, device):
    """Double each family's budget until two attempts fail to improve its score by 2%."""
    best_predictions = []
    log, selected = [], {}
    _, first_fold = folds[0]
    features = first_fold.train_windows.shape[-1]
    for family in FAMILIES:
        stale, budget = 0, START
        anchor = np.inf
        best_score = None
        while stale < 2:
            width = closest_width(family, budget, features)
            path = output_dir / f"{family}_{width}_oof.npy"
            output = np.full(len(y), np.nan)
            for mask, fold in folds:
                output[mask] = fit_window_model(family, width, fold, kan, device, 0)
            if not np.isfinite(output).all():
                raise ValueError("Incomplete OOF predictions")
            np.save(path, output)
            metrics, _ = summarize(ids, y, output)
            score = np.sqrt(metrics["macro_rmse_pp"] * metrics["macro_mape_pct"])
            if score <= .98*anchor:
                anchor, stale = score, 0
            else:
                stale += 1
            if best_score is None or score < best_score:
                selected[family] = width
                best_score = score
                best_output = output
            log.append(dict(family=family, budget=budget, width=width, parameters=parameter_count(family, width, features),
                            **metrics, score=score, doublings_without_gain=stale))
            pd.DataFrame(log).to_csv(output_dir / "curve.csv", index=False)
            print(f"{family} {width=} {budget=} {score=:.4f} {stale=}", flush=True)
            budget *= 2
        best_predictions.append(best_output)
    mat = np.column_stack(best_predictions)
    valid = np.isfinite(y) & (y > 0)
    weights = (cell_bagged_weights(mat[valid], y[valid], ids[valid]) if len(np.unique(ids[valid])) >= 3
               else np.full(len(FAMILIES), 1/len(FAMILIES)))
    return dict(widths=selected, weights=dict(zip(FAMILIES, weights, strict=True)))
