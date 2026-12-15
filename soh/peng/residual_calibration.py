"""Recalibrate a frozen online SoH prediction using residuals of development cells."""

import numpy as np

from soh.metrics import pooled_scores, summarize
from soh.peng.evaluation import paired_risk


# SoH is a fraction. Each local estimate covers +/- 2.5 percentage points.
CENTERS = np.arange(0, 1.501, .025)
HALF_WIDTH = .025
SHARES = (0., .5, 1.)
METRICS = ["rmse_pp", "mape_pct"]


def fit_curve(prediction, truth, cells):
    """Median residual per cell and neighbourhood, then median across cells."""
    prediction = np.asarray(prediction)
    truth = np.asarray(truth)
    cells = np.asarray(cells)
    if not (prediction.shape == truth.shape == cells.shape and prediction.ndim == 1 and len(cells)):
        raise ValueError("Expected aligned development forecasts, targets and cells")
    if not np.isfinite(prediction).all() or not np.isfinite(truth).all() or (truth <= 0).any():
        raise ValueError("Non-finite prediction or invalid development target")
    local = [[] for _ in CENTERS]
    for cell in np.unique(cells):
        on_cell = cells == cell
        x = prediction[on_cell]
        residual = truth[on_cell] - x
        for i, center in enumerate(CENTERS):
            mask = abs(x - center) <= HALF_WIDTH
            if mask.sum() >= 5:
                local[i].append(np.median(residual[mask]))
    offsets = []
    for values in local:
        n = len(values)
        # Five cells halve the correction.
        shift = np.clip(np.median(values), -.01, .01) * n / (n + 5) if n >= 3 else 0.
        offsets.append(float(shift))
    return dict(offsets=offsets, support=[len(values) for values in local])


def correct(prediction, curve, share):
    """Interpolate the offset at the current SoH estimate."""
    prediction = np.asarray(prediction, dtype=float)
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite forecast")
    if share == 0:
        return prediction.copy()
    offset = np.interp(prediction, CENTERS, curve["offsets"], left=0., right=0.)
    return prediction + share * offset


def crossfit(prediction, truth, cells, folds):
    """Predict a residual for each development battery from the other folds only."""
    predictions = np.empty_like(prediction, dtype=float)
    assigned = np.zeros(len(prediction), dtype=bool)
    for fold in folds:
        train = np.isin(cells, fold["source"])
        valid = np.isin(cells, fold["valid"])
        if (train & valid).any() or not (train | valid).all() or assigned[valid].any() or not valid.any():
            raise ValueError("Overlapping, incomplete or repeated battery folds")
        curve = fit_curve(prediction[train], truth[train], cells[train])
        predictions[valid] = correct(prediction[valid], curve, 1.)
        assigned[valid] = True
    if not assigned.all():
        raise ValueError("Missing validation forecasts")
    return predictions


def select(prediction, truth, cells, folds):
    """Require a gain of more than one paired standard error without raising either pooled error."""
    calibrated = crossfit(prediction, truth, cells, folds)
    baseline = summarize(cells, truth, prediction)[1][METRICS].to_numpy()
    reference = np.array(pooled_scores(truth, prediction))
    best_share, best_risk = 0., 0.
    candidates = []
    for share in SHARES:
        forecast = prediction + share * (calibrated - prediction)
        battery_scores = summarize(cells, truth, forecast)[1][METRICS].to_numpy()
        pooled = np.asarray(pooled_scores(truth, forecast))
        risk = paired_risk(battery_scores, baseline) if baseline.any() else 0.
        candidates.append(dict(share=share, risk=risk, rmse_pp=pooled[0], mape_pct=pooled[1]))
        if risk < best_risk - 1e-10 and (pooled <= reference).all():
            best_share, best_risk = share, risk
    curve = fit_curve(prediction, truth, cells) if best_share else None
    return dict(share=best_share, curve=curve), candidates
