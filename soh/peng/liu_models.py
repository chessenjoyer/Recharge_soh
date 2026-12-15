"""Liu's Table 7.1 networks trained on Peng's strict-online training contexts."""

import importlib
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch

from soh.peng.data import build_features, cell_rows, source_bounds, targets, training_context

NAMES = ("PIKAN_opt", "PIKAN_medium", "PINN_opt", "KAN", "KAN_medium", "MLP", "CNN", "Transformer")
PHYSICS = set(NAMES[:3])
BATCH = 512


def load_classes(source, device):
    sys.path.insert(0, str(source.resolve()))
    try:
        comparisons = importlib.import_module("Model.Compare_Models")
        comparisons.device = device
        classes = {name: getattr(comparisons, "kan" if name == "KAN" else name)
                   for name in NAMES if name not in PHYSICS}
        for name in NAMES[:3]:
            module = importlib.import_module("Model." + name)
            module.device = device
            classes[name] = getattr(module, name)
        return classes
    finally:
        sys.path.remove(str(source.resolve()))


def matrices(source, query, author, nominal, seed, manifest, device, *, indices=None, query_indices=None):
    if {c.cell_id for c in source} & {c.cell_id for c in query}:
        raise ValueError("Battery overlap")
    bounds = source_bounds(source)
    x, q = [build_features(cells, *bounds, ("raw",), author)["raw"] for cells in (source, query)]
    y = targets(source, nominal)
    cells, rows = cell_rows(source)
    if indices is None:
        indices, _ = training_context(author, y, seed, manifest)
    if query_indices is not None:
        q = q[query_indices]
    # Preserve every sampled label. Use the next cycle only if it too is in the
    # published context and the original row numbers are consecutive in this cell.
    position = {idx: i for i, idx in enumerate(indices)}
    partner = np.arange(len(indices))
    for i, idx in enumerate(indices):
        if idx + 1 in position and cells[idx] == cells[idx+1] and rows[idx+1] == rows[idx]+1:
            partner[i] = position[idx+1]
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)
    return tensor(x[indices]), tensor(y[indices, None]), torch.as_tensor(partner, device=device), tensor(q)


def stopping_data(source, author, nominal, seed, manifest, device):
    """Split only sampled training rows, keeping whole cells on each side."""
    ids, _ = cell_rows(source)
    indices, _ = training_context(author, targets(source, nominal), seed, manifest)
    names = np.unique(ids[indices])
    if len(names) < 2:
        raise ValueError("Early stopping needs at least two sampled source cells")
    held = np.random.default_rng(seed).permutation(names)[:max(1, round(len(names) / 5))]
    fit = [c for c in source if c.cell_id not in held]
    val = [c for c in source if c.cell_id in held]
    mask = np.isin(ids, held)
    def local_positions(selected):
        return np.searchsorted(np.flatnonzero(selected), indices[selected[indices]])
    fit_rows, val_rows = local_positions(~mask), local_positions(mask)
    data = matrices(fit, val, author, nominal, seed, None, device,
                    indices=fit_rows, query_indices=val_rows)
    labels = targets(val, nominal)[val_rows]
    val_ids = cell_rows(val)[0][val_rows]
    record = dict(fit_cells=[c.cell_id for c in fit], stop_cells=[c.cell_id for c in val],
                  fit_rows=len(fit_rows), stop_rows=len(val_rows))
    return data, labels, val_ids, record


def fit_predict(name, cls, data, seed, device, epochs, warmup_epochs, *, limit=None, monitor=None):
    from Model.PIKAN_opt import LR_Scheduler

    x, y, partner, query = data
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    args = SimpleNamespace(save_folder=None, log_dir=None, epochs=epochs, warmup_epochs=warmup_epochs,
                           warmup_lr=.002, lr=.01, final_lr=.0002, lr_F=.001,
                           F_layers_num=3, F_hidden_dim=60, alpha=.7, beta=.2)
    physics = name in PHYSICS
    model = (cls(args) if physics else cls()).to(device)
    if physics:
        model.clear_logger()
        scheduler = model.scheduler
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.warmup_lr)
        scheduler = LR_Scheduler(optimizer, args.warmup_epochs, args.warmup_lr, epochs, args.lr, args.final_lr)
    gen = torch.Generator(device=device).manual_seed(seed)
    predict = model.predict if physics else model
    def forecast():
        model.eval()
        with torch.inference_mode():
            return torch.cat([predict(block).reshape(-1) for block in query.split(BATCH)]).cpu().numpy()
    scores = []
    best_epoch = 0
    best_score = float("inf")
    if monitor is not None:
        labels, cells, patience = monitor
        _, inverse = np.unique(cells, return_inverse=True)
        counts = np.bincount(inverse)
    for epoch in range(1, (limit or epochs) + 1):
        model.train()
        batches = torch.randperm(len(y), generator=gen, device=device).split(BATCH)
        if physics:
            pairs = ((x[b], x[partner[b]], y[b], y[partner[b]]) for b in batches)
            model.train_one_epoch(epoch, pairs)
        else:
            for b in batches:
                loss = torch.nn.functional.mse_loss(model(x[b]), y[b])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        scheduler.step()
        if monitor is not None:
            squared = (forecast() - labels) ** 2
            score = float(100 * np.sqrt(np.bincount(inverse, weights=squared) / counts).mean())
            if not np.isfinite(score):
                raise ValueError(f"Non-finite early-stopping score for {name}")
            scores.append(score)
            if score < best_score:
                best_score, best_epoch = score, epoch
            if epoch - best_epoch >= patience:
                break
    if monitor is not None:
        return dict(best_epoch=best_epoch, stopped_epoch=epoch, best_rmse_pp=best_score, curve_rmse_pp=scores)
    pred = forecast()
    if not np.isfinite(pred).all():
        raise ValueError(f"Non-finite predictions from {name}, seed {seed}")
    return pred
