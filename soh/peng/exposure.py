"""Fit SoH as an early level minus irreversible exposure plus a reversible charge residual."""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from soh.peng.data import cell_rows, early_reference_delta, targets, training_context
from soh.peng.history import ema


NAME = "exposure_damage"
ABLATIONS = ("exposure_without_recovery", "exposure_unconstrained")
REGIMES = 8
CYCLES_PER_UNIT = 200


def memberships(sensors, centers, bandwidth_sq):
    log_weights = -.5 * cdist(sensors, centers, "sqeuclidean") / bandwidth_sq
    weights = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def fit_regimes(observed, seed, n_regimes=REGIMES):
    """Learn charge regimes from the sampled training sensor rows."""
    scaler = StandardScaler().fit(observed)
    z = np.clip(scaler.transform(observed), -8, 8)
    centers = KMeans(n_clusters=n_regimes, random_state=seed, n_init=3).fit(z).cluster_centers_
    nearest = np.min(cdist(z, centers, "sqeuclidean"), axis=1)
    return scaler, centers, max(float(np.median(nearest)), .1)


def design(cell, scaler, centers, bandwidth_sq):
    """Restart at each cell; one exposure increment per retained charge, starting after the first."""
    z = np.clip(scaler.transform(cell.X), -8, 8)
    initial = z - early_reference_delta(z, k=5)
    slow = ema(z, span=64)
    regime = memberships(z, centers, bandwidth_sq)
    exposure = (np.cumsum(regime, axis=0) - regime[0]) / CYCLES_PER_UNIT
    reversible = np.column_stack((z - slow, regime - memberships(slow, centers, bandwidth_sq)))
    level = np.column_stack((np.ones(len(z)), initial, memberships(initial, centers, bandwidth_sq)))
    return np.column_stack((level, reversible, -exposure))


def fit_coefficients(x, y, ids, constrain_damage=True, *, n_regimes=REGIMES):
    _, cells, counts = np.unique(ids, return_inverse=True, return_counts=True)
    row_weight = np.sqrt(len(y) / (len(counts) * counts[cells]))
    penalty = np.ones(x.shape[1])
    penalty[0] = 0.
    penalty[-n_regimes:] = .1
    matrix = np.vstack((row_weight[:, None] * x, np.diag(np.sqrt(penalty))))
    response = np.r_[row_weight * y, np.zeros(x.shape[1])]
    if not constrain_damage:
        return np.linalg.lstsq(matrix, response, rcond=None)[0]
    lower = np.full(x.shape[1], -np.inf)
    lower[-n_regimes:] = 0.
    fit = lsq_linear(matrix, response, bounds=(lower, np.inf), method="bvls", tol=1e-10)
    if not fit.success:
        raise ValueError(f"Exposure fit did not converge: {fit.message}")
    return fit.x


def design_matrices(source, query, idx, seed):
    observed = np.concatenate([c.X for c in source])[idx]
    regimes = fit_regimes(observed, seed)
    train = np.concatenate([design(c, *regimes) for c in source])[idx]
    test = np.concatenate([design(c, *regimes) for c in query])
    return train, test, cell_rows(source)[0][idx]


def predictions(source, query, api, seed, manifest, nominal, names):
    if NAME not in names:
        return {}
    if {c.cell_id for c in source}.intersection(c.cell_id for c in query):
        raise ValueError("Overlapping train and query cells")
    y = targets(source, nominal)
    idx, _ = training_context(api, y, seed, manifest)
    x, query_x, ids = design_matrices(source, query, idx, seed)
    results = {NAME: query_x @ fit_coefficients(x, y[idx], ids)}
    if ABLATIONS[0] in names:
        level_columns = 1 + source[0].X.shape[1] + REGIMES
        columns = np.r_[0:level_columns, x.shape[1]-REGIMES:x.shape[1]]
        results[ABLATIONS[0]] = query_x[:, columns] @ fit_coefficients(x[:, columns], y[idx], ids)
    if ABLATIONS[1] in names:
        results[ABLATIONS[1]] = query_x @ fit_coefficients(x, y[idx], ids, constrain_damage=False)
    return results
