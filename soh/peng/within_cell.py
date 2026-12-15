"""Linear extrapolation plus a bounded quadratic response to charge history."""

import numpy as np
from sklearn.decomposition import PCA

MODES = {"quadratic_context": 1.0, "quadratic_within_cell": 0.15, "linear_within_cell": 0.15}


def _design(train, query):
    """Keep linear tails while restricting pair interactions to the source sensor range."""
    low, center, high = np.quantile(train, (0.05, 0.5, 0.95), axis=0)
    span = high - low
    valid = span > 1e-10
    if not valid.any():
        return np.zeros((len(train), 1)), np.zeros((len(query), 1)), 1
    x, q = [(a[:, valid] - center[valid]) / span[valid] for a in (train, query)]
    pca = PCA(n_components=min(20, *x.shape), svd_solver="full")
    pca.fit(np.clip(x, -3, 3))
    spread = np.maximum(np.sqrt(pca.explained_variance_), 0.15)

    def expand(values):
        linear = pca.transform(values) / spread
        local = np.tanh(linear / 2)
        i, j = np.triu_indices(local.shape[1])
        return np.column_stack((linear, local[:, i] * local[:, j]))

    return expand(x), expand(q), len(spread)


def fit_predict(train, target, cells, query, modes=MODES):
    """Fit on within-cell contrasts and shrink intercept differences between source cells."""
    x, q, d = _design(np.asarray(train), np.asarray(query))
    target, cells = np.asarray(target), np.asarray(cells)
    _, groups, counts = np.unique(cells, return_inverse=True, return_counts=True)
    y_mean = np.bincount(groups, weights=target) / counts
    x_mean = np.stack([x[groups == g].mean(axis=0) for g in range(len(counts))])
    within_x, within_y = x - x_mean[groups], target - y_mean[groups]
    weights = 1 / (counts[groups] * len(counts))
    within_cov = within_x.T @ (within_x * weights[:, None])
    within_xy = within_x.T @ (within_y * weights)
    center, offset = x_mean.mean(axis=0), y_mean.mean()
    between_x, between_y = x_mean - center, y_mean - offset
    between_cov = between_x.T @ between_x / len(counts)
    between_xy = between_x.T @ between_y / len(counts)
    estimates = {}
    for mode, weight in modes.items():
        size = d if mode == "linear_within_cell" else x.shape[1]
        # A stronger penalty on interactions retains stable linear tails.
        ridge = np.r_[np.full(d, 0.0008), np.full(size - d, 0.0015)]
        gram = within_cov[:size, :size] + weight * between_cov[:size, :size] + np.diag(ridge)
        beta = np.linalg.solve(gram, within_xy[:size] + weight * between_xy[:size])
        estimates[mode] = offset + (q[:, :size] - center[:size]) @ beta
    return estimates
