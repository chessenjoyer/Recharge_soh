"""Backward selection of up to five models from out-of-fold predictions."""

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from soh.constants import MAX_ENSEMBLE_MODELS
from soh.peng.ensemble import component_count


def select_weights(frame):
    """Return nonnegative weights rounded to whole percentages.

    Average RMSE and MAPE across cells, then scale each by its best single
    model score. Both metrics count equally. Try removing each model in
    turn and keep the best refitted ensemble. TabM counts twice.
    """
    if frame.index.names != ["cell", "original_row"] or not frame.index.is_unique:
        raise ValueError("Expected unique validation rows indexed by cell and original_row")
    if not frame.columns.is_unique or "target" not in frame or len(frame.columns) < 2:
        raise ValueError("Expected a target and distinct forecast columns")
    names = sorted(frame.columns.drop("target"))
    target = frame.target.to_numpy(dtype=float)
    if not len(target) or not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("Expected finite, positive validation SoH")
    errors = np.ascontiguousarray(frame[names].to_numpy(dtype=float) - target[:, None])
    if not np.isfinite(errors).all():
        raise ValueError("Missing or non-finite validation forecasts")
    cells = frame.index.get_level_values("cell")
    _, ids, counts = np.unique(cells, return_inverse=True, return_counts=True)
    row_weight = 1.0 / (len(counts) * counts[ids])
    relative_weight = row_weight / target

    def cell_rmse(residual):
        return np.sqrt(np.bincount(ids, weights=residual**2) / counts)

    single_rmse = np.array([cell_rmse(column).mean() for column in errors.T])
    single_mape = np.abs(errors).T @ relative_weight
    rmse_scale = max(single_rmse.min(), 1e-12)
    mape_scale = max(single_mape.min(), 1e-12)
    single_scores = .5 * (single_rmse / rmse_scale + single_mape / mape_scale)
    best_single = int(np.argmin(single_scores))

    def objective(weights, columns):
        residual = columns @ weights
        battery_rmse = cell_rmse(residual)
        cost = .5 * (battery_rmse.mean() / rmse_scale
                     + np.abs(residual) @ relative_weight / mape_scale)
        slope = (row_weight * residual / np.maximum(battery_rmse[ids], 1e-15) / rmse_scale
                 + np.sign(residual) * relative_weight / mape_scale)
        return cost, .5 * (columns.T @ slope)

    def fit(support):
        columns = np.ascontiguousarray(errors[:, support])
        initial = np.full(len(support), 1.0 / len(support))
        result = minimize(objective, initial, args=(columns,), jac=True, method="SLSQP",
                          bounds=[(0., 1.)] * len(support),
                          constraints=[dict(type="eq", fun=lambda w: w.sum()-1.,
                                            jac=lambda w: np.ones_like(w))],
                          options=dict(maxiter=120, ftol=1e-9))
        if not np.isfinite(result.x).all() or abs(result.x.sum() - 1.) > 1e-6:
            raise RuntimeError(f"No feasible convex blend: {result.message}")
        weights = np.maximum(result.x, 0)
        weights /= weights.sum()
        return objective(weights, columns)[0], weights

    if len(names) == 1 or single_rmse[best_single] == 0:
        return {names[best_single]: 1.0}
    with threadpool_limits(limits=1, user_api="blas"):
        support = list(range(len(names)))
        _, weights = fit(support)
        while component_count(names[i] for i, w in zip(support, weights) if w > 1e-8) > MAX_ENSEMBLE_MODELS:
            active = [i for i, w in zip(support, weights) if w > 1e-8]
            trials = []
            for omitted in active:
                keep = [i for i in active if i != omitted]
                score, fitted = fit(keep)
                trials.append((score, keep, fitted))
            _, support, weights = min(trials, key=lambda trial: trial[0])

        weights[weights <= 1e-8] = 0.
        percent = weights * (100 / weights.sum())
        units = np.floor(percent).astype(int)
        remainder = 100 - units.sum()
        units[np.argsort(-(percent-units), kind="stable")[:remainder]] += 1
        columns = np.ascontiguousarray(errors[:, support])
        # Rounding can move the optimum one grid point for correlated heads.
        score = objective(units / 100, columns)[0]
        while True:
            move, lowest = None, score
            for donor in np.flatnonzero(units):
                for receiver in np.flatnonzero(weights):
                    if donor == receiver:
                        continue
                    candidate = units.copy()
                    candidate[donor] -= 1
                    candidate[receiver] += 1
                    cost = objective(candidate / 100, columns)[0]
                    if cost < lowest - 1e-12:
                        move, lowest = candidate, cost
            if move is None:
                break
            units, score = move, lowest
    if single_scores[best_single] <= score + 1e-12:
        return {names[best_single]: 1.0}
    return {names[i]: float(n / 100) for i, n in zip(support, units) if n}
