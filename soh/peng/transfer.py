"""Transfer SoH from nearby training cycles in a supervised charge-feature space."""
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler

from soh.peng.data import cell_rows, early_reference_delta, source_bounds, targets, training_context
from soh.peng.history import ema


NAME = "neighbour_transfer"


def signature(cell, lower, span):
    sensors = (cell.X - lower) / span
    smooth = ema(sensors, 8)
    return np.column_stack((sensors, smooth, early_reference_delta(smooth),
                            smooth - ema(sensors, 32), np.log1p(np.arange(len(sensors)) / 200)))


def local_predict(train, target, donor_ids, query):
    """Local linear interpolation, with repeated neighbours from one donor downweighted."""
    tree = cKDTree(train)
    predictions = []
    for start in range(0, len(query), 512):
        block = query[start:start + 512]
        dist, idx = tree.query(block, k=min(48, len(train)))
        donors = donor_ids[idx]
        multiplicity = (donors[:, :, None] == donors[:, None, :]).sum(axis=2)
        radius = np.maximum(dist[:, -1:], 1e-8)
        weight = np.exp(-2 * (dist / radius) ** 2) / np.sqrt(multiplicity)
        weight /= weight.sum(axis=1, keepdims=True)
        delta = (train[idx] - block[:, None, :]) / radius[:, :, None]
        center = np.einsum("nk,nkd->nd", weight, delta)
        average = (target[idx] * weight).sum(axis=1)
        centered = delta - center[:, None, :]
        covariance = np.einsum("nk,nki,nkj->nij", weight, centered, centered)
        covariance += .02 * np.eye(train.shape[1])
        rhs = np.einsum("nk,nki,nk->ni", weight, centered, target[idx] - average[:, None])
        slope = np.linalg.solve(covariance, rhs[..., None])[..., 0]
        predictions.append(average - (center * slope).sum(axis=1))
    return np.concatenate(predictions)


def predictions(source, query, api, seed, manifest, nominal, names):
    if NAME not in names:
        return {}
    if {c.cell_id for c in source}.intersection(c.cell_id for c in query):
        raise ValueError("Overlapping train and query cells")
    y = targets(source, nominal)
    idx, _ = training_context(api, y, seed, manifest)
    bounds = source_bounds(source)
    train = np.concatenate([signature(c, *bounds) for c in source])[idx]
    query_x = np.concatenate([signature(c, *bounds) for c in query])
    pls = PLSRegression(n_components=6).fit(train, y[idx])
    train_z = pls.transform(train)
    scale = StandardScaler().fit(train_z)
    donor = np.unique(cell_rows(source)[0][idx], return_inverse=True)[1]
    return {NAME: local_predict(scale.transform(train_z), y[idx], donor,
                                scale.transform(pls.transform(query_x)))}
