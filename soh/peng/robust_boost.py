"""Boost smooth charge-feature responses with equal weight per source battery."""

import numpy as np

PENALTIES = {"shape_boost": 0.0, "cell_shape_boost": 4.0}
QUANTILES = (0.01, 0.10, 0.30, 0.50, 0.70, 0.90, 0.99)


def _basis(values, knots):
    """Linear interpolation between consecutive knots, constant beyond the end knots."""
    x = np.clip(values, knots[0], knots[-1])
    right = np.clip(np.searchsorted(knots, x), 1, len(knots) - 1)
    fraction = (x - knots[right - 1]) / (knots[right] - knots[right - 1])
    basis = np.zeros((len(x), len(knots)))
    rows = np.arange(len(x))
    basis[rows, right - 1] = 1 - fraction
    basis[rows, right] = fraction
    return basis


def fit_predict(train, target, cells, query, penalties=PENALTIES, *, rounds=220, rate=0.15):
    """Fit additive splines by boosting one feature per round.

    Each cell contributes equally to the squared error. The optional
    penalty targets the mean signed error within each cell.
    """
    train, query = np.asarray(train), np.asarray(query)
    target, cells = np.asarray(target), np.asarray(cells)
    if train.ndim != 2 or query.ndim != 2 or train.shape[1] != query.shape[1]:
        raise ValueError("Incompatible feature dimensions")
    if target.shape != (len(train),) or cells.shape != target.shape or not len(target):
        raise ValueError("Expected one target and cell identifier per training row")
    if not all(np.isfinite(a).all() for a in (train, query, target)):
        raise ValueError("Non-finite model inputs")
    _, groups, counts = np.unique(cells, return_inverse=True, return_counts=True)
    n_cells = len(counts)
    row_weight = 1 / (n_cells * counts[groups])
    center = row_weight @ target
    y = target - center
    knots = np.quantile(train, QUANTILES, axis=0).T
    columns, grids, bases, blocks = [], [], [], []
    start = 0
    for column, grid in enumerate(knots):
        grid = np.unique(grid)
        if len(grid) < 3:
            continue
        columns.append(column)
        grids.append(grid)
        bases.append(_basis(train[:, column], grid))
        blocks.append(slice(start, start + len(grid)))
        start += len(grid)
    if not blocks:
        return {name: np.full(len(query), center) for name in penalties}
    matrix = np.column_stack(bases)
    mean_matrix = np.stack([matrix[groups == k].mean(axis=0) for k in range(n_cells)])
    mean_y = np.bincount(groups, weights=y) / counts
    gram = matrix.T @ (matrix * row_weight[:, None])
    moment = matrix.T @ (y * row_weight)
    group_gram = mean_matrix.T @ mean_matrix / n_cells
    group_moment = mean_matrix.T @ mean_y / n_cells
    estimates = {}
    for name, strength in penalties.items():
        curvature = gram + strength * group_gram
        gradient = moment + strength * group_moment
        inverses = []
        for block in blocks:
            n = block.stop - block.start
            d2 = np.diff(np.eye(n), n=2, axis=0)
            smooth = (1 + strength) * (0.002 * (d2.T @ d2) + 1e-6 * np.eye(n))
            inverses.append(np.linalg.inv(curvature[block, block] + smooth))
        coef = np.zeros(matrix.shape[1])
        for _ in range(rounds):
            updates = [h @ gradient[b] for b, h in zip(blocks, inverses)]
            gains = [step @ gradient[b] for step, b in zip(updates, blocks)]
            i = int(np.argmax(gains))
            step, block = rate * updates[i], blocks[i]
            coef[block] += step
            gradient -= curvature[:, block] @ step
        prediction = np.full(len(query), center)
        for column, grid, block in zip(columns, grids, blocks):
            if np.any(coef[block]):
                prediction += np.interp(query[:, column], grid, coef[block])
        estimates[name] = prediction
    return estimates
