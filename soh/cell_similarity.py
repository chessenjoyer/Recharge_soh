"""Online ridge regression and residual transfer conditioned on early charge measurements."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler

CONFIGS = {
    "donor_ridge": ("ridge", 1.0),
    "donor_local_ridge": ("ridge", .25),
    "donor_residual": ("residual", 1.0),
    "donor_local_residual": ("residual", .25),
}


def design(x, rows):
    reference = np.median(x[:min(8, len(x))], axis=0)
    references = np.broadcast_to(reference, x.shape).copy()
    for i in range(min(7, len(x))):
        references[i] = np.median(x[:i + 1], axis=0)
    age = np.log1p(rows)[:, None]
    return np.column_stack((x, x*x, x-references, age, age*age))


def predict_by_similarity(source, query, ids, target, names, *, equal_donors=False):
    # Only sampled source measurements determine feature scaling and only their targets enter the fit.
    raw = np.concatenate([c.X for c in source])
    scaler = MinMaxScaler(feature_range=(-1, 1)).fit(raw[ids])
    train = [scaler.transform(c.X) for c in source]
    train_x = np.concatenate([design(x, cell.rows) for x, cell in zip(train, source)])[ids]
    groups = np.repeat(np.arange(len(source)), [len(x) for x in train])[ids]
    age = np.log1p(np.concatenate([c.rows for c in source])[ids])
    donors = np.unique(groups)
    global_model = Ridge(alpha=1.).fit(train_x, target)
    residual = target - global_model.predict(train_x)
    masks = [groups == d for d in donors]
    signatures = np.array([[np.median(train[d][:k], axis=0) for d in donors] for k in range(1, 9)])
    values = {name: [] for name in names}
    for cell in query:
        x = scaler.transform(cell.X)
        matrix = design(x, cell.rows)
        query_age = np.log1p(cell.rows)
        global_prediction = global_model.predict(matrix)
        cell_pred = {n: np.empty(len(x)) for n in names}
        for k in range(1, min(8, len(x)) + 1):
            rows = slice(k-1, None if k == 8 else k)
            signature = np.median(x[:k], axis=0)
            distances = np.mean((signatures[k-1] - signature)**2, axis=1)
            scale = max(np.median(distances), 1e-9)
            for name in names:
                kind, width = CONFIGS[name]
                weights = (np.ones(len(donors)) if equal_donors else
                           np.exp(-(distances - distances.min()) / (width*scale)))
                weights /= weights.sum()
                if kind == "ridge":
                    sample_weight = np.zeros(len(ids))
                    for mask, w in zip(masks, weights):
                        sample_weight[mask] = w * len(ids) / mask.sum()
                    local = Ridge(alpha=1.).fit(train_x, target, sample_weight=sample_weight)
                    cell_pred[name][rows] = local.predict(matrix[rows])
                else:
                    pred = global_prediction[rows].copy()
                    for w, mask in zip(weights, masks):
                        # Average donor residuals close in log age. Three pseudo-observations shrink sparse tails.
                        for start in range(0, len(pred), 256):
                            part = slice(start, start+256)
                            delta = query_age[rows][part, None] - age[mask][None, :]
                            kernel = np.exp(-.5*(delta/.25)**2)
                            pred[part] += w * (kernel @ residual[mask]) / (3 + kernel.sum(axis=1))
                    cell_pred[name][rows] = pred
        for n in names:
            values[n].append(cell_pred[n])
    return {n: np.concatenate(p) for n,p in values.items()}
