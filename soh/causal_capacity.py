"""Cycle-level SoH regressors using only the observed charge history of each cell."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist, pdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer


@dataclass(frozen=True)
class Candidate:
    name: str
    view: str
    family: str
    physics_strength: float = 0.0
    rbf_centres: int = 240


CANDIDATES = (
    Candidate("ridge", "raw", "linear"),
    Candidate("spline_raw", "raw", "spline"),
    Candidate("spline_trend", "trend", "spline"),
    Candidate("rbf_raw", "raw", "rbf"),
    Candidate("rbf_trend", "trend", "rbf"),
    Candidate("pi_rbf_trend", "trend", "rbf", physics_strength=8.0),
    Candidate("histgb_trend", "trend", "histgb"),
)


def charge_views(cells, lower, span):
    """Build raw and trend features per cycle, resetting the averages for each cell."""
    raw, trend = [], []
    for cell in cells:
        signals = 2.0 * (cell.X - lower) / span - 1.0
        frame = pd.DataFrame(signals)
        fast = frame.ewm(span=5, adjust=False).mean().to_numpy()
        slow = frame.ewm(span=25, adjust=False).mean().to_numpy()
        # Use the running mean until all eight reference cycles are available.
        reference = frame.iloc[:8].expanding().mean().to_numpy()[np.minimum(np.arange(len(frame)), 7)]
        age = np.arange(len(frame)) / 200.0
        raw.append(np.column_stack((signals, age)))
        trend.append(np.column_stack((signals, fast, slow, slow - reference, age)))
    return {"raw": np.concatenate(raw), "trend": np.concatenate(trend)}


class BasisRegressor:
    """Ridge on scaled features and a spline or RBF expansion of their PLS scores."""

    def __init__(self, candidate, seed):
        self.candidate = candidate
        self.seed = seed

    def coordinates(self, x):
        z = np.clip((x - self.center) / self.scale, -5, 5)
        return z, self.projection.transform(z) / self.projection_scale

    def basis(self, x):
        z, latent = self.coordinates(x)
        if self.candidate.family == "spline":
            nonlinear = self.splines.transform(np.clip(latent, -6, 6))
        else:
            distances = cdist(latent, self.centres, metric="sqeuclidean")
            nonlinear = np.exp(-distances / self.bandwidth)
        return np.column_stack((np.ones(len(z)), z, nonlinear))

    def fit(self, x, y, cells, rows):
        self.center = np.median(x, axis=0)
        lo, hi = np.quantile(x, [0.1, 0.9], axis=0)
        self.scale = hi - lo
        self.scale[self.scale < 1e-8] = 1.0
        z = np.clip((x - self.center) / self.scale, -5, 5)
        self.projection = PLSRegression(n_components=6, scale=False)
        latent = self.projection.fit_transform(z, y)[0]
        self.projection_scale = np.maximum(np.std(latent, axis=0), 1e-6)
        latent /= self.projection_scale
        if self.candidate.family == "spline":
            self.splines = SplineTransformer(n_knots=8, knots="uniform", include_bias=False)
            self.splines.fit(np.clip(latent, -6, 6))
            alpha = 0.12
        else:
            ids = np.random.default_rng(self.seed).choice(len(y), min(self.candidate.rbf_centres, len(y)), replace=False)
            self.centres = latent[ids]
            self.bandwidth = max(np.median(pdist(self.centres, metric="sqeuclidean")) * 0.45, 1e-6)
            alpha = 0.025
        features = self.basis(x)
        system = features.T @ features
        system.flat[::len(system) + 1] += alpha
        system[0, 0] -= alpha  # free intercept
        rhs = features.T @ y
        self.weights = solve(system, rhs, assume_a="pos")
        if self.candidate.physics_strength:
            order = np.lexsort((rows, cells))
            before, after = order[:-1], order[1:]
            gap = rows[after] - rows[before]
            adjacent = (cells[before] == cells[after]) & (gap > 0) & (gap <= 8)
            delta = (features[after[adjacent]] - features[before[adjacent]]) / np.sqrt(gap[adjacent, None])
            # Only pairs with increasing predicted SoH contribute to the next penalty.
            strength = self.candidate.physics_strength
            for _ in range(6):
                increasing = delta[delta @ self.weights > 0]
                self.weights = solve(system + strength * (increasing.T @ increasing), rhs, assume_a="pos")
        return self

    def predict(self, x):
        return np.concatenate([self.basis(x[i:i + 2048]) @ self.weights for i in range(0, len(x), 2048)])


def fit_candidate(candidate, x, y, cells, rows, seed):
    if candidate.family == "linear":
        return Ridge(alpha=1.0).fit(x, y)
    if candidate.family == "histgb":
        return HistGradientBoostingRegressor(
            max_iter=200, max_leaf_nodes=15, min_samples_leaf=12, l2_regularization=0.5,
            early_stopping=False, random_state=seed,
        ).fit(x, y)
    return BasisRegressor(candidate, seed).fit(x, y, cells, rows)
