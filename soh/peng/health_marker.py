"""Transfer a single monotone charging indicator chosen on inner training batteries."""

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

from soh.peng.data import cell_rows, early_reference_delta, targets, training_context
from soh.peng.history import ema


NAME = "monotone_charge_marker"


def features(cell):
    smoothed = ema(cell.X, span=8)
    return np.column_stack((cell.X, early_reference_delta(smoothed)))


@dataclass(frozen=True)
class Curve:
    knots: np.ndarray
    levels: np.ndarray
    sign: int

    def predict(self, x):
        x = self.sign * np.asarray(x)
        p = np.interp(x, self.knots, self.levels)
        if len(self.knots) < 3:
            return p
        # Use a broad boundary secant; cap extrapolated changes at 2 percentage points.
        n = max(1, len(self.knots) // 5)
        left = (self.levels[n]-self.levels[0]) / (self.knots[n]-self.knots[0])
        right = (self.levels[-1]-self.levels[-1-n]) / (self.knots[-1]-self.knots[-1-n])
        below = np.clip(left * np.minimum(x - self.knots[0], 0.), -.02, 0.)
        above = np.clip(right * np.maximum(x - self.knots[-1], 0.), 0., .02)
        return p + below + above


def fit_curve(x, y, ids):
    cells, cell_index, counts = np.unique(ids, return_inverse=True, return_counts=True)
    associations = []
    for cell in cells:
        ix = ids == cell
        if ix.sum() >= 3 and np.ptp(x[ix]) > 1e-12 and np.ptp(y[ix]) > 1e-12:
            associations.append(np.corrcoef(x[ix], y[ix])[0, 1])
    sign = -1 if associations and np.median(associations) < 0 else 1
    z = sign * x
    if np.ptp(z) <= 1e-12:
        return Curve(np.array([z[0]]), np.array([np.average(y, weights=1/counts[cell_index])]), sign)
    fit = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(z, y, sample_weight=1/counts[cell_index])
    knots = np.unique(np.quantile(z, np.linspace(.01, .99, 31)))
    return Curve(knots, fit.predict(knots), sign)


def choose_marker(x, y, ids):
    """Rank one-feature curves by transfer error to batteries withheld inside the source context."""
    cells = np.unique(ids)
    if len(cells) < 2:
        raise ValueError("A training context needs at least two batteries for indicator selection")
    costs = []
    folds = list(GroupKFold(min(3, len(cells))).split(x, groups=ids))
    for col in range(x.shape[1]):
        losses = []
        for train, valid in folds:
            curve = fit_curve(x[train, col], y[train], ids[train])
            error = curve.predict(x[valid, col]) - y[valid]
            for cell in np.unique(ids[valid]):
                mask = ids[valid] == cell
                losses.append(np.sqrt(np.mean(error[mask]**2)) + np.mean(abs(error[mask])/y[valid][mask]))
        costs.append(np.mean(losses) + np.std(losses, ddof=1)/np.sqrt(len(losses)))
    best = int(np.argmin(costs))
    return best, fit_curve(x[:, best], y, ids), costs[best]


def predictions(source, query, api, seed, manifest, nominal, wanted):
    if set(wanted) != {NAME} or {c.cell_id for c in source}.intersection(c.cell_id for c in query):
        raise ValueError("Unexpected marker or train/query overlap")
    y = targets(source, nominal)
    idx, _ = training_context(api, y, seed, manifest)
    x = np.concatenate([features(c) for c in source])[idx]
    ids = cell_rows(source)[0][idx]
    col, curve, risk = choose_marker(x, y[idx], ids)
    q = np.concatenate([features(c)[:, col] for c in query])
    raw = api.data.FEATURE_COLS
    label = raw[col] if col < len(raw) else "early_delta_" + raw[col - len(raw)]
    return {NAME: curve.predict(q)}, dict(marker=label, sign=curve.sign, inner_risk=risk,
                                         source_cells=len(np.unique(ids)), context_rows=len(idx))
