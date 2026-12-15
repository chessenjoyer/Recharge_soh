"""Source-only ridge on multiscale charge histories with an optional radial residual."""
import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from soh.peng.data import early_reference_delta, source_bounds, targets, training_context
from soh.peng.history import ema


TRAJECTORY = ("trajectory_ridge", "trajectory_radial")


def features(cell, lower, span):
    x = (cell.X - lower) / span
    fast, slow = ema(x, 8), ema(x, 48)
    age = np.arange(len(x))[:, None] / 200
    return np.column_stack([x, fast, slow, fast-slow, early_reference_delta(slow), age, np.log1p(age)])


def predictions(source, query, api, seed, manifest, nominal, models):
    wanted = set(TRAJECTORY).intersection(models)
    if not wanted:
        return {}
    if {c.cell_id for c in source}.intersection(c.cell_id for c in query):
        raise ValueError("Overlapping trajectory batteries")
    y = targets(source, nominal)
    idx, _ = training_context(api, y, seed, manifest)
    bounds = source_bounds(source)
    x = np.concatenate([features(c, *bounds) for c in source])[idx]
    q = np.concatenate([features(c, *bounds) for c in query])
    y = y[idx]
    scaler = StandardScaler().fit(x)
    x, q = scaler.transform(x), scaler.transform(q)
    linear = Ridge(alpha=10.).fit(x, y)
    base = linear.predict(q)
    result = {"trajectory_ridge": base}
    if "trajectory_radial" in wanted:
        pls = PLSRegression(n_components=6, scale=False).fit(x, y)
        z, u = pls.transform(x), pls.transform(q)
        zscale = StandardScaler().fit(z)
        z, u = zscale.transform(z), zscale.transform(u)
        centers = z[np.random.default_rng(seed).choice(len(z), min(len(z), 128), replace=False)]
        width = max(np.median(pdist(centers)), 1e-6)
        def radial(a):
            return np.exp(-2 * cdist(a, centers, "sqeuclidean") / width**2)
        correction = Ridge(alpha=.5).fit(radial(z), y - linear.predict(x))
        result["trajectory_radial"] = base + np.concatenate([correction.predict(radial(chunk))
                                        for chunk in np.array_split(u, max(1, (len(u)+2047)//2048))])
    return {k: result[k] for k in wanted}
