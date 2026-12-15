"""Causal early-charge features and ExtraTrees fitting for Yohannes splits."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from soh.yohannes.chemistry_data import SIGNALS


FOREST = dict(n_estimators=48, max_depth=12, min_samples_leaf=4, max_features=1.0, n_jobs=1, random_state=42)
MAX_PER_CELL = 150
ANCHOR_COUNT = 5


def features(x, rows, anchored):
    """Use current scaled charge signals, cycle and, optionally, deviations from early charges."""
    if len(x) != len(rows) or x.ndim != 2 or x.shape[1] < len(SIGNALS) + 1:
        raise ValueError('Features and cell metadata do not align')
    values = x[:, :len(SIGNALS)]
    base = np.column_stack((values, x[:, -1]))
    if not anchored:
        return base
    result = np.empty_like(values)
    cells = rows.cell.to_numpy()
    cycles = rows.cycle.to_numpy()
    starts = np.r_[0, np.flatnonzero(cells[1:] != cells[:-1]) + 1, len(cells)]
    if len(starts) - 1 != len(np.unique(cells)):
        raise ValueError('Expected contiguous rows for each cell')
    for start, stop in zip(starts[:-1], starts[1:]):
        if np.any(np.diff(cycles[start:stop]) <= 0):
            raise ValueError('Expected increasing cycles within each cell')
        first = values[start:min(start + ANCHOR_COUNT, stop)]
        partial = np.cumsum(first, axis=0) / np.arange(1, len(first) + 1)[:, None]
        idx = np.minimum(np.arange(stop - start), len(first) - 1)
        result[start:stop] = values[start:stop] - partial[idx]
    return np.column_stack((base, result))


def fit_predict(x, meta, part, anchored):
    """Fit only on sampled training cells; give each training cell equal total weight."""
    train = meta['train']
    selected = []
    for _, indices in train.groupby('cell', sort=False).indices.items():
        selected.extend(indices[np.linspace(0, len(indices) - 1, min(len(indices), MAX_PER_CELL), dtype=int)])
    selected = np.asarray(selected, dtype=int)
    cells = train.cell.to_numpy()[selected]
    _, inverse, counts = np.unique(cells, return_inverse=True, return_counts=True)
    weights = len(selected) / (len(counts) * counts[inverse])
    model = ExtraTreesRegressor(**FOREST)
    model.fit(features(x['train'], train, anchored)[selected], train.target.to_numpy()[selected], sample_weight=weights)
    return model.predict(features(x[part], meta[part], anchored))
