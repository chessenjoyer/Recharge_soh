"""Two-branch charge-history network with matched growth-penalty controls."""

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch import nn

MODES = ("trend_free", "trend_total", "trend_slow")


def design(cells, scaler):
    slow_rows, fast_rows = [], []
    for cell in cells:
        raw = scaler.transform(cell.X)
        slow = raw.copy()
        for i in range(1, len(raw)):
            slow[i] = slow[i-1] + (raw[i] - slow[i-1]) / 8
        reference = np.cumsum(raw[:8], axis=0) / np.arange(1, min(8, len(raw)) + 1)[:, None]
        reference = reference[np.minimum(np.arange(len(raw)), 7)]
        age = np.log1p(cell.rows) / 5
        slow_rows.append(np.column_stack((slow, slow - reference, age)))
        fast_rows.append(np.column_stack((raw, raw - slow)))
    return tuple(torch.as_tensor(np.concatenate(blocks), dtype=torch.float32)
                 for blocks in (slow_rows, fast_rows))


class CapacityNet(nn.Module):
    def __init__(self, slow_dim, fast_dim):
        super().__init__()
        self.slow = nn.Sequential(nn.Linear(slow_dim, 48), nn.SiLU(), nn.Linear(48, 32),
                                  nn.SiLU(), nn.Linear(32, 1))
        self.fast = nn.Sequential(nn.Linear(fast_dim, 24), nn.SiLU(), nn.Linear(24, 1), nn.Tanh())

    def forward(self, slow, fast):
        trend = self.slow(slow).flatten()
        return trend + 1.5 * self.fast(fast).flatten(), trend


def fit_predictions(source, query, ids, labels, seed, modes):
    """Output in SoH fractions. Internally errors and the bounded correction use percentage points."""
    scaler = MinMaxScaler(feature_range=(-1, 1)).fit(np.concatenate([c.X for c in source])[ids])
    x = tuple(part[ids] for part in design(source, scaler))
    incoming = design(query, scaler)
    cells = np.repeat(np.arange(len(source)), [len(c.X) for c in source])[ids]
    rows = np.concatenate([c.rows for c in source])[ids]
    order = np.lexsort((rows, cells))
    left, right = order[:-1], order[1:]
    gap = rows[right] - rows[left]
    keep = (cells[left] == cells[right]) & (gap > 0) & (gap <= 8)
    left, right = left[keep], right[keep]
    scale = torch.tensor(np.sqrt(gap[keep]), dtype=torch.float32)
    center = labels.mean()
    target = torch.tensor(100 * (labels - center), dtype=torch.float32)
    predictions = {}
    for mode in modes:
        if mode not in MODES:
            raise ValueError(mode)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = CapacityNet(x[0].shape[1], x[1].shape[1])
        optimizer = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.001)
        for epoch in range(320):
            if epoch == 240:
                optimizer.param_groups[0]["lr"] = .001
            total, slow = net(*x)
            loss = (total - target).square().mean()
            if mode != "trend_free" and len(left):
                component = slow if mode == "trend_slow" else total
                growth = (component[right] - component[left]) / scale
                loss = loss + 8 * growth.relu().square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            total, _ = net(*incoming)
            predictions[mode] = center + total.numpy().astype(float) / 100
    return predictions
