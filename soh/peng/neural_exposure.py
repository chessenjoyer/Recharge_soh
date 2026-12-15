"""Fit cell-specific nonnegative damage rates and a signed transient correction."""
import numpy as np
import torch
from torch import nn

from soh.peng import exposure
from soh.peng.data import cell_rows, targets, training_context


NAME = "neural_exposure"
MAX_EPOCHS = 200
PATIENCE = 20
HIDDEN = 12


def fingerprint_design(cells, regimes):
    matrices, first_charge = [], []
    for cell in cells:
        x = exposure.design(cell, *regimes)
        matrices.append(x)
        first_charge.append(np.broadcast_to(x[0, 1:1+cell.X.shape[1]], (len(x), cell.X.shape[1])))
    return np.concatenate(matrices), np.concatenate(first_charge)


def head(inputs, outputs, hidden=HIDDEN):
    layers = nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, outputs))
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return layers


class DamageNet(nn.Module):
    def __init__(self, coefficients, sensors, n_regimes=exposure.REGIMES, hidden=HIDDEN):
        super().__init__()
        self.register_buffer("linear", torch.as_tensor(coefficients, dtype=torch.float32))
        self.n_regimes = n_regimes
        self.n_level = 1 + sensors + n_regimes
        self.rate = head(sensors, n_regimes, hidden)
        self.transient = head(sensors + n_regimes, 1, hidden)

    def parts(self, x, fingerprint):
        # A fixed first-charge fingerprint makes each rate constant during the life of one cell.
        n = self.n_regimes
        multiplier = torch.exp(.7 * torch.tanh(self.rate(fingerprint)))
        damage = (-x[:, -n:] * self.linear[-n:] * multiplier).sum(dim=1)
        features = x[:, self.n_level:-n]
        at_zero = self.transient(torch.zeros_like(features[:1]))
        transient = .035 * torch.tanh(self.transient(features) - at_zero).squeeze(1)
        return damage, transient

    def forward(self, x, fingerprint):
        damage, transient = self.parts(x, fingerprint)
        return x[:, :-self.n_regimes] @ self.linear[:-self.n_regimes] - damage + transient


def tensors(data, indices=None):
    return tuple(torch.as_tensor(a if indices is None else a[indices], dtype=torch.float32) for a in data)


def train(data, y, cells, indices, seed, epochs, stop_indices=None, *, n_regimes=exposure.REGIMES, hidden=HIDDEN):
    x, fp = tensors(data, indices)
    coefficients = exposure.fit_coefficients(data[0][indices], y[indices], cells[indices], n_regimes=n_regimes)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = DamageNet(coefficients, fp.shape[1], n_regimes, hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.01)
    truth = torch.as_tensor(y[indices], dtype=torch.float32)
    _, ids, counts = np.unique(cells[indices], return_inverse=True, return_counts=True)
    weights = torch.as_tensor(len(ids)/(len(counts)*counts[ids]), dtype=torch.float32)
    if stop_indices is not None:
        stop_data = tensors(data, stop_indices)
        stop_target = y[stop_indices]
        _, cell, count = np.unique(cells[stop_indices], return_inverse=True, return_counts=True)
    best_score, best_epoch = np.inf, 0
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        pred = model(x, fp)
        loss = (weights * (pred-truth).square()).mean()
        loss.backward()
        optimizer.step()
        if stop_indices is None:
            continue
        with torch.no_grad():
            residual = model(*stop_data).numpy() - stop_target
        score = np.sqrt(np.bincount(cell, weights=residual**2)/count).mean()
        if not np.isfinite(score):
            raise ValueError("Non-finite neural damage validation error")
        if score < best_score:
            best_score, best_epoch = score, epoch
        if epoch - best_epoch >= PATIENCE:
            break
    return model, best_epoch, epoch


def predictions(source, query, api, seed, manifest, nominal, names, *, audit=None):
    if NAME not in names:
        return {}
    if {c.cell_id for c in source}.intersection(c.cell_id for c in query):
        raise ValueError("Overlapping train and query batteries")
    y = targets(source, nominal)
    sample, _ = training_context(api, y, seed, manifest)
    ids, _ = cell_rows(source)
    sampled_ids = np.unique(ids[sample])
    if len(sampled_ids) < 2:
        raise ValueError("Neural damage early stopping needs two source batteries")
    holdout = np.random.default_rng(seed).permutation(sampled_ids)[:max(1, round(len(sampled_ids)/5))]
    held = np.isin(ids[sample], holdout)
    inner, stop = sample[~held], sample[held]
    sensors = np.concatenate([c.X for c in source])
    inner_regimes = exposure.fit_regimes(sensors[inner], seed)
    inner_data = fingerprint_design(source, inner_regimes)
    # Tiny full-batch networks benefit from one CPU thread; preserve the caller's setting.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        _, epoch, stopped = train(inner_data, y, ids, inner, seed, MAX_EPOCHS, stop)
        regimes = exposure.fit_regimes(sensors[sample], seed)
        full = fingerprint_design(source, regimes)
        model, _, _ = train(full, y, ids, sample, seed, epoch)
        with torch.no_grad():
            pred = model(*tensors(fingerprint_design(query, regimes))).numpy()
    finally:
        torch.set_num_threads(threads)
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite neural damage prediction")
    if audit is not None:
        audit.append(dict(seed=seed, best_epoch=epoch, stopped_epoch=stopped,
                          inner_cells=len(sampled_ids)-len(holdout), stop_cells=len(holdout),
                          inner_rows=len(inner), stop_rows=len(stop), refit_rows=len(sample)))
    return {NAME: pred}
