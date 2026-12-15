"""Pair source charges from different cells at matched SoH during training."""

import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor


GROUPS = {"XJTU-2C", "XJTU-3C", "XJTU-RW", "TJU-1"}
MODES = {f"{family}_{suffix}": (family, suffix == "mixup")
         for family in ("extra", "hist", "matern") for suffix in ("control", "mixup")}


def pairs(target, cells, seed=42, tolerance=.0075):
    """Draw a donor row from another cell inside the predefined source-label band."""
    target, cells = np.asarray(target), np.asarray(cells)
    if target.shape != cells.shape or target.ndim != 1 or not np.isfinite(target).all():
        raise ValueError("Expected finite aligned source labels and cell identifiers")
    rng = np.random.default_rng(seed)
    order = np.argsort(target, kind="stable")
    ordered = target[order]
    starts = np.searchsorted(ordered, target - tolerance)
    stops = np.searchsorted(ordered, target + tolerance, side="right")
    base, donors = [], []
    for i, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        possible = order[start:stop]
        possible = possible[cells[possible] != cells[i]]
        if len(possible):
            base.append(i)
            donors.append(rng.choice(possible))
    count = len(base)
    weights = rng.uniform(.2, .8, count)
    outside = rng.random(count) < .20
    weights[outside] = rng.uniform(-.15, -.03, outside.sum())
    return np.asarray(base, dtype=int), np.asarray(donors, dtype=int), weights


def _interpolate(data, a, b, weight):
    if data.ndim == 2:
        weight = weight[:, None]
    return data[a] + weight * (data[b] - data[a])


def _kernel_design(x, y, synthetic, query):
    # Fit the supervised projection and select the landmarks on real source rows only.
    center = np.median(x, axis=0)
    span = np.subtract(*np.quantile(x, (.95, .05), axis=0))
    span[span < 1e-8] = 1.
    arrays = [np.clip((a - center) / span, -4., 4.) for a in (x, synthetic, query)]
    projection = PLSRegression(n_components=min(8, x.shape[1], len(x) - 1), scale=False).fit(arrays[0], y)
    z = projection.transform(arrays[0])
    scale = np.maximum(z.std(axis=0), .1)
    landmarks = z[np.random.default_rng(42).permutation(len(z))[:192]] / scale
    length = max(np.median(pdist(landmarks)) / 1.8, .25)

    def kernel(rows):
        radius = np.sqrt(3) * cdist(rows, landmarks) / length
        return (1 + radius) * np.exp(-radius)

    def design(a):
        if not len(a):
            return np.empty((0, 1 + z.shape[1] + len(landmarks)))
        coords = projection.transform(a) / scale
        return np.column_stack((np.ones(len(a)), coords, kernel(coords)))

    penalty = np.eye(1 + z.shape[1] + len(landmarks)) * .2
    penalty[0, 0] = 1e-9
    penalty[-len(landmarks):, -len(landmarks):] = .05 * kernel(landmarks) + 1e-5 * np.eye(len(landmarks))
    return [design(a) for a in arrays], penalty


def fit_predict(train, target, cells, query, modes=MODES):
    """Evaluate matched synthetic and original-only contexts using the same estimators."""
    x, y, q = np.asarray(train), np.asarray(target), np.asarray(query)
    a, b, weight = pairs(y, cells)
    synthetic = _interpolate(x, a, b, weight)
    labels = _interpolate(y, a, b, weight)
    kernel = None
    if any(family == "matern" for family, _ in modes.values()):
        kernel = _kernel_design(x, y, synthetic, q)
    predictions = {}
    for name, (family, augment) in modes.items():
        xx, xs, qq = (x, synthetic, q) if family != "matern" else kernel[0]
        if augment:
            xx, yy = np.vstack((xx, xs)), np.r_[y, labels]
            row_weights = np.r_[np.ones(len(y)), np.full(len(labels), .7)]
        else:
            yy, row_weights = y, np.ones(len(y))
        # Keep the total weight fixed so adding rows does not dilute regularization.
        row_weights *= len(y) / row_weights.sum()
        if family == "matern":
            covariance = xx.T @ (xx * row_weights[:, None]) + kernel[1]
            predictions[name] = qq @ np.linalg.solve(covariance, xx.T @ (yy * row_weights))
            continue
        if family == "extra":
            model = ExtraTreesRegressor(n_estimators=96, min_samples_leaf=2, max_features=.7,
                                        max_depth=16, n_jobs=2, random_state=42)
        else:
            model = HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=15, min_samples_leaf=12,
                                                  learning_rate=.055, l2_regularization=.3,
                                                  early_stopping=False, random_state=42)
        predictions[name] = model.fit(xx, yy, sample_weight=row_weights).predict(qq)
    return predictions
