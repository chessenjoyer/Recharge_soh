"""Ensemble weights from out-of-fold predictions."""

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from soh.metrics import summarize
from soh.constants import MAX_ENSEMBLE_MODELS


def cell_bagged_weights(oof, target, cells):
    """Average stacking weights across leave-one-cell-out fits.

    Each cell has equal weight regardless of cycle count. If the shortlist
    exceeds the model limit, refit on the columns with the highest mean weights.
    """
    values = np.asarray(oof, dtype=float)
    target = np.asarray(target, dtype=float)
    cells = np.asarray(cells)
    if values.ndim != 2 or not values.shape[1] or len(values) != len(target) or len(target) != len(cells):
        raise ValueError("Expected one row per development target and one column per model")
    if not np.isfinite(values).all() or not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("Invalid development forecast or target")
    batteries, ids = np.unique(cells, return_inverse=True)
    if len(batteries) < 3:
        raise ValueError("Leave-one-battery-out stacking requires at least three development batteries")
    errors = values - target[:, None]
    moments = []
    for idx in range(len(batteries)):
        e = errors[ids == idx]
        moments.append(e.T @ e / len(e))
    moments = np.stack(moments)
    jackknife = (moments.sum(axis=0) - moments) / (len(batteries) - 1)

    def aggregate(columns):
        n = len(columns)
        start = np.full(n, 1.0 / n)
        weights = []
        for cov in jackknife[:, columns][:, :, columns]:
            scale = max(float(cov.diagonal().min()), 1e-12)
            matrix = cov / scale + np.eye(n) / (len(batteries) - 1)
            matrix /= max(float(matrix.diagonal().max()), 1.0)
            result = minimize(lambda w: w @ matrix @ w, start, jac=lambda w: 2 * matrix @ w,
                              method="SLSQP", bounds=[(0, 1)] * n,
                              constraints=[dict(type="eq", fun=lambda w: w.sum() - 1,
                                                jac=lambda w: np.ones_like(w))],
                              options=dict(ftol=1e-10, maxiter=300))
            if not result.success:
                raise ValueError(f"Battery-weighted stack did not converge: {result.message}")
            weights.append(result.x)
        mean = np.maximum(np.mean(weights, axis=0), 0)
        return mean / mean.sum()

    names = np.arange(values.shape[1])
    weights = aggregate(names)
    if len(names) > MAX_ENSEMBLE_MODELS:
        keep = np.sort(np.argsort(-weights, kind="stable")[:MAX_ENSEMBLE_MODELS])
        sparse = np.zeros_like(weights)
        sparse[keep] = aggregate(keep)
        weights = sparse
    weights[weights < 1e-8] = 0
    return weights / weights.sum()


def select_blend(predictions, target, cells, best_model):
    """Add one model at a time to minimize RMSE and MAPE relative to Ridge."""
    valid = np.isfinite(target) & (target > 0)
    truth = target[valid]
    _, ids, counts = np.unique(cells[valid], return_inverse=True, return_counts=True)
    errors = {name: values[:, valid] - truth for name, values in predictions.items()}

    def metric(error):
        squared = np.stack([np.bincount(ids, weights=e**2) / counts for e in error])
        return np.array([np.sqrt(squared).mean(), (np.abs(error / truth) / counts[ids]).sum(axis=1).mean() / len(counts)])

    baseline = metric(errors["ridge"]).clip(min=1e-12)

    def objective(error):
        return float((metric(error) / baseline).mean())

    chosen = {best_model: 1.0}
    combined = errors[best_model]
    cost = objective(combined)
    for _ in range(MAX_ENSEMBLE_MODELS - 1):
        next_cost, candidate = cost, None
        for name, error in errors.items():
            if name in chosen:
                continue
            difference = error - combined
            optimum = minimize_scalar(lambda w: objective(combined + w * difference), bounds=(0, 1), method="bounded")
            # Convexity limits the search to the two grid points bracketing the optimum.
            lower = min(99, max(0, int(np.floor(100 * optimum.x))))
            for w in (lower / 100, (lower + 1) / 100):
                if not 0 < w < 1:
                    continue
                candidate_cost = objective(combined + w * difference)
                if candidate_cost < next_cost - 1e-10:
                    next_cost, candidate = candidate_cost, (name, w)
        if candidate is None:
            break
        name, w = candidate
        chosen = {model: weight * (1 - w) for model, weight in chosen.items()}
        chosen[name] = w
        combined = (1 - w) * combined + w * errors[name]
        cost = next_cost
    return chosen, cost


def validation_score(ids, target, prediction):
    metrics, _ = summarize(ids, target, np.asarray(prediction))
    return np.sqrt(metrics["macro_rmse_pp"] * metrics["macro_mape_pct"])


def mix(frame, weights):
    return sum(frame[name].to_numpy() * weight for name, weight in weights.items())


def freeze_blend(frame, pool, old, neural, tabm):
    """Select the Peng ensemble with the lowest geometric mean of validation RMSE and MAPE."""
    cells, target = frame.cell.to_numpy(), frame.target.to_numpy()
    weights = cell_bagged_weights(frame[pool], target, cells)
    mixed = {name: float(w) for name, w in zip(pool, weights, strict=True) if w > 0}
    options = {"incumbent": old, "neural": neural}
    if tabm in mixed and len(mixed) == MAX_ENSEMBLE_MODELS:
        # TabM counts twice, so try dropping each other component.
        for name in mixed:
            if name != tabm:
                options["mixed_without_" + name] = {
                    k: w / (1 - mixed[name]) for k, w in mixed.items() if k != name
                }
    else:
        options["mixed"] = mixed
    costs = {name: float(validation_score(cells, target, mix(frame, w))) for name, w in options.items()}
    winner = min(options, key=costs.get)
    return options[winner], winner, costs


def blend_with_incumbent(frame, families, incumbent):
    """Compare the extended blend with the Liu, Zhao or Yohannes baseline, keeping the baseline on ties."""
    target, cells = frame.target.to_numpy(), frame.cell.to_numpy()
    # select_blend uses the column named "ridge" to normalize both errors.
    anchor = "ridge" if "ridge" in families else next(iter(incumbent))
    lookup = {("ridge" if name == anchor else name): name for name in families}
    predictions = {key: frame[name].to_numpy()[None, :] for key, name in lookup.items()}
    best = min(lookup, key=lambda key: validation_score(cells, target, predictions[key][0]))
    fitted, _ = select_blend(predictions, target, cells, best)
    extended = {lookup[key]: weight for key, weight in fitted.items()}
    options = {"incumbent": incumbent, "extended": extended}
    choice = min(options, key=lambda key: validation_score(cells, target, mix(frame, options[key])))
    return options[choice], choice
