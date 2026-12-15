"""Gaussian-process point estimate with separate charge and causal drift kernels."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist
from sklearn.preprocessing import StandardScaler

from soh.peng.data import early_reference_delta, targets, training_context


NAME = "additive_charge_gp"


def blocks(cells):
    raw, drift = [], []
    for cell in cells:
        x = cell.X
        age = np.log1p(np.arange(len(x)) / 200)
        raw.append(x)
        drift.append(np.column_stack([early_reference_delta(x), age]))
    return np.concatenate(raw), np.concatenate(drift)


def kernel(a, b, raw_scale, drift_scale):
    # Matérn-5/2 on current descriptors and rational-quadratic (shape 1) on drift.
    r = np.sqrt(5.) * cdist(a[0], b[0]) / raw_scale
    charge = (1 + r + r**2/3) * np.exp(-r)
    d2 = cdist(a[1], b[1], metric="sqeuclidean") / drift_scale**2
    return charge + .5/(1 + .5*d2)


def posterior(source, query, api, seed, manifest, nominal, prior=None):
    if {cell.cell_id for cell in source}.intersection(cell.cell_id for cell in query):
        raise ValueError("Overlapping train and query batteries")
    y = targets(source, nominal)
    idx, _ = training_context(api, y, seed, manifest)
    if len(idx) > 2048:
        raise ValueError("Expected Peng context of at most 2048 cycles")
    y = y[idx]
    train, test, length = [], [], []
    sample = np.random.default_rng(seed).choice(len(idx), min(256, len(idx)), replace=False)
    for x, q in zip(blocks(source), blocks(query), strict=True):
        scaler = StandardScaler().fit(x[idx])
        z = scaler.transform(x[idx])
        train.append(z)
        test.append(scaler.transform(q))
        distances = pdist(z[sample])
        length.append(max(float(np.median(distances)), 1e-6) if len(distances) else 1.)
    gram = kernel(train, train, *length)
    gram.flat[::len(y)+1] += .02
    if prior is None:
        train_mean = y.mean()
        query_mean = np.full(len(test[0]), train_mean)
    else:
        train_mean, query_mean = prior(source, query, idx, y, seed)
    coef = cho_solve(cho_factor(gram, lower=True, overwrite_a=True, check_finite=False),
                     y - train_mean, check_finite=False)
    pred = np.empty(len(test[0]))
    for start in range(0, len(pred), 512):
        part = slice(start, start + 512)
        pred[part] = query_mean[part] + kernel([z[part] for z in test], train, *length) @ coef
    return pred


def predictions(source, query, api, seed, manifest, nominal, names):
    if NAME not in names:
        return {}
    return {NAME: posterior(source, query, api, seed, manifest, nominal)}
