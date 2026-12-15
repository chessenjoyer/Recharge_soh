"""Comparable per-cycle regressors with paired physics ablations."""

from dataclasses import dataclass
import hashlib
import importlib.util
import json

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
import torch
from torch import nn

from soh.constants import (
    LIU_COMMIT,
    LIU_KAN_LAYER_SHA256,
    SOH_SEARCH_BATCH_SIZE,
    SOH_SEARCH_LR,
    SOH_SEARCH_MAX_PAIRS_PER_EPOCH,
    TABPFN_CONTEXT_ROWS,
    TABPFN_ESTIMATORS,
    TABPFN_V3_CHECKPOINT,
    SoHArchitecture,
)


def pinned_kan(source):
    relative = "Model/efficient_kan.py"
    path = source / relative
    content = path.read_bytes()
    # Git converts LF to CRLF on many Windows checkouts.
    if hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest() != LIU_KAN_LAYER_SHA256:
        raise ValueError("Liu's KAN layer differs from the pinned source")
    manifest_path = source / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_bytes())
        record = next((row for row in manifest['files'] if row['path'] == relative), {})
        if manifest['commit'] != LIU_COMMIT or record.get('sha256') != hashlib.sha256(content).hexdigest():
            raise ValueError("Liu's KAN snapshot differs from the pinned manifest")
    spec = importlib.util.spec_from_file_location("recharge_pinned_kan", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.KAN


class Sine(nn.Module):
    def forward(self, x):
        return x.sin()


class NeuralSoH(nn.Module):
    def __init__(self, dimensions, architecture, kan):
        super().__init__()
        self.include_age_derivative = architecture.family == "wang"
        widths = [dimensions, *([architecture.width] * architecture.depth), 1]
        if architecture.family == "kan":
            self.predictor = kan(widths)
        else:
            layers = []
            for a, b in zip(widths[:-2], widths[1:-1], strict=True):
                layers.extend((nn.Linear(a, b), Sine(), nn.Dropout(0.2)))
            self.predictor = nn.Sequential(*layers, nn.Linear(widths[-2], 1))
        self.dynamics = None
        if architecture.pde:
            # Wang supplies the age derivative to F. Liu's PIKAN excludes it.
            self.dynamics = (
                kan([2 * dimensions, architecture.width, 1]) if architecture.family == "kan"
                else nn.Sequential(nn.Linear(2 * dimensions + 1, architecture.width), Sine(),
                                   nn.Linear(architecture.width, 1))
            )

    def forward(self, x):
        return 1.0 + self.predictor(x)

    def residual(self, x, estimate):
        derivative, = torch.autograd.grad(estimate.sum(), x, create_graph=True)
        dynamics_input = derivative if self.include_age_derivative else derivative[:, :-1]
        learned_rate = self.dynamics(torch.cat((x, estimate, dynamics_input), dim=1))
        return derivative[:, -1:] - learned_rate


def battery_weights(cell_ids):
    _, inverse, counts = np.unique(cell_ids, return_inverse=True, return_counts=True)
    weights = 1 / counts[inverse]
    return (weights / weights.mean()).astype(np.float32)


@dataclass
class FrozenTabPFN:
    context_x: np.ndarray
    context_y: np.ndarray
    seed: int
    estimator: object

    def predict(self, x):
        return self.estimator.predict(x)


def fit_tabpfn(x, y, seed, checkpoint):
    if checkpoint is None or checkpoint.name != TABPFN_V3_CHECKPOINT or not checkpoint.is_file():
        raise FileNotFoundError(f"TabPFN requires the local Prior Labs checkpoint {TABPFN_V3_CHECKPOINT}")
    from tabpfn import TabPFNRegressor

    if len(x) > TABPFN_CONTEXT_ROWS:
        ids = np.random.default_rng(seed).choice(len(x), TABPFN_CONTEXT_ROWS, replace=False)
        x, y = x[ids], y[ids]
    estimator = TabPFNRegressor(model_path=checkpoint, random_state=seed, device="cpu",
                                n_estimators=TABPFN_ESTIMATORS, ignore_pretraining_limits=True)
    estimator.fit(x, y)
    return FrozenTabPFN(x, y, seed, estimator)


def fit_model(architecture, x, y, cells, *, epochs, seed, device, kan, tabpfn_checkpoint=None, cycles=None):
    valid = np.isfinite(y) & (y > 0)
    if not valid.any():
        raise ValueError("No valid SoH labels in the training fold")
    if architecture.family == "tabpfn":
        return fit_tabpfn(x[valid], y[valid], seed, tabpfn_checkpoint)
    if architecture.family == "ridge":
        return Ridge(alpha=1.0).fit(x[valid], y[valid], sample_weight=battery_weights(cells[valid]))
    if architecture.family == "histgb":
        model = HistGradientBoostingRegressor(max_iter=160, max_leaf_nodes=15, min_samples_leaf=12,
                                              l2_regularization=0.5, early_stopping=False, random_state=seed)
        return model.fit(x[valid], y[valid], sample_weight=battery_weights(cells[valid]))

    if cycles is not None:
        return fit_context_network(architecture, x[valid], y[valid], cells[valid], cycles[valid], epochs, seed, device, kan)

    # Raw row indices are retained throughout preprocessing. Missing targets break adjacent pairs.
    left = np.flatnonzero((cells[:-1] == cells[1:]) & valid[:-1] & valid[1:])
    if not len(left):
        raise ValueError("No consecutive labelled cycles in the training fold")
    torch.manual_seed(seed)
    model = NeuralSoH(x.shape[1], architecture, kan).to(device)
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SOH_SEARCH_LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    values = torch.as_tensor(x, device=device)
    labels = torch.as_tensor(y[:, None], device=device)
    starts = torch.as_tensor(left, device=device)
    weights = torch.as_tensor(battery_weights(cells[left])[:, None], device=device)
    for _ in range(epochs):
        sampled = torch.randperm(len(left), generator=rng, device=device)[:SOH_SEARCH_MAX_PAIRS_PER_EPOCH]
        for ids in sampled.split(SOH_SEARCH_BATCH_SIZE):
            first, last = starts[ids], starts[ids] + 1
            pair = torch.cat((values[first], values[last])).requires_grad_(bool(architecture.pde))
            p, q = model(pair).chunk(2)
            a, b = labels[first], labels[last]
            loss = (weights[ids] * ((p - a).square() + (q - b).square())).mean() / 2
            if architecture.pde:
                before, after = model.residual(pair, torch.cat((p, q))).square().chunk(2)
                pde = (weights[ids] * (before + after)).mean() / 2
                direction = (weights[ids] * torch.relu((q - p) * (a - b))).mean()
                loss = loss + architecture.pde * pde + architecture.direction * direction
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        schedule.step()
    return model.eval()


def fit_context_network(architecture, x, y, cells, cycles, epochs, seed, device, kan):
    """Use every labelled context row and apply the direction loss to true adjacent cycles."""
    order = np.lexsort((cycles, cells))
    x, y, cells, cycles = x[order], y[order], cells[order], cycles[order]
    starts = np.flatnonzero((cells[:-1] == cells[1:]) & (cycles[1:] == cycles[:-1] + 1))
    torch.manual_seed(seed)
    model = NeuralSoH(x.shape[1], architecture, kan).to(device)
    rng = torch.Generator(device=device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SOH_SEARCH_LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    values = torch.as_tensor(x, dtype=torch.float32, device=device)
    labels = torch.as_tensor(y[:, None], dtype=torch.float32, device=device)
    weights = torch.as_tensor(battery_weights(cells)[:, None], device=device)
    pair_indices = torch.as_tensor(starts, device=device)
    pair_weights = torch.as_tensor(battery_weights(cells[starts])[:, None], device=device) if len(starts) else None
    for _ in range(epochs):
        batches = torch.randperm(len(x), generator=rng, device=device).split(SOH_SEARCH_BATCH_SIZE)
        if architecture.direction and len(starts):
            order = torch.randperm(len(starts), generator=rng, device=device)
            pair_batches = torch.tensor_split(order, len(batches))
        else:
            pair_batches = (None,) * len(batches)
        for ids, pair_ids in zip(batches, pair_batches, strict=True):
            batch = values[ids].requires_grad_(bool(architecture.pde))
            estimate = model(batch)
            loss = (weights[ids] * (estimate - labels[ids]).square()).mean()
            if architecture.pde:
                residual = model.residual(batch, estimate)
                loss = loss + architecture.pde * (weights[ids] * residual.square()).mean()
            if pair_ids is not None and len(pair_ids):
                left = pair_indices[pair_ids]
                delta = model(values[left + 1]) - model(values[left])
                direction = (pair_weights[pair_ids] * torch.relu(delta * (labels[left] - labels[left + 1]))).mean()
                loss = loss + architecture.direction * direction
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        schedule.step()
    return model.eval()


@torch.inference_mode()
def predict_model(model, x):
    if not isinstance(model, nn.Module):
        return model.predict(x)
    parameter = next(model.parameters())
    values = torch.as_tensor(x, dtype=parameter.dtype, device=parameter.device)
    return torch.cat([model(part).ravel() for part in values.split(4096)]).cpu().numpy()


def save_model(model, destination):
    if isinstance(model, nn.Module):
        torch.save({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                   destination / "model.pt")
    elif isinstance(model, FrozenTabPFN):
        np.savez_compressed(destination / "tabpfn_context.npz", x=model.context_x, y=model.context_y, seed=model.seed)
    else:
        joblib.dump(model, destination / "model.joblib")


def load_model(folder, metadata, dimensions, kan, tabpfn_checkpoint=None):
    architecture = SoHArchitecture(**metadata["architecture"])
    if architecture.family == "tabpfn":
        with np.load(folder / "tabpfn_context.npz", allow_pickle=False) as data:
            return fit_tabpfn(data["x"], data["y"], int(data["seed"].item()), tabpfn_checkpoint)
    if architecture.family in {"ridge", "histgb"}:
        return joblib.load(folder / "model.joblib")
    model = NeuralSoH(dimensions, architecture, kan)
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    return model.eval()
