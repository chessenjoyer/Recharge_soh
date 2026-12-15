"""Causal linear-trend smoothing with optional agreement among ensemble members."""

import numpy as np

from soh.metrics import pooled_scores, summarize
from soh.peng.evaluation import paired_risk
from soh.peng.history import segments_for


METRICS = ["rmse_pp", "mape_pct"]
BLOCKS = (4, 12, 32)
STRENGTHS = (.5, 1.)
IDENTITY = dict(block=0, gate="none", strength=0.)


def _linear_endpoint(values, block):
    """Extrapolate two adjacent past block means to the current sample."""
    t = np.arange(len(values))
    k = np.maximum(1, np.minimum((t + 1) // 2, block))
    k[0] = 0
    csum = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)])
    end = t + 1
    mid = end - k
    divisor = np.maximum(1, k)[:, None]
    recent = (csum[end] - csum[mid]) / divisor
    previous = (csum[mid] - csum[mid - k]) / divisor
    slope = (recent - previous) / divisor
    estimate = recent + .5 * (divisor - 1) * slope
    estimate[0] = values[0]
    return estimate


def innovations(prediction, members, weights, cells, rows, block):
    """Return trend adjustment and vote disagreement at this cycle, reset on gaps."""
    y = np.asarray(prediction, dtype=float)
    members = np.asarray(members, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if not len(y) or y.ndim != 1 or members.shape != (len(y), len(weights)):
        raise ValueError("Misaligned member forecasts")
    if not np.isfinite(members).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite ensemble forecasts")
    if block < 1 or not np.isclose(weights.sum(), 1.) or (weights < 0).any():
        raise ValueError("Expected a positive block and convex ensemble weights")
    cells, rows = np.asarray(cells), np.asarray(rows)
    if cells.shape != rows.shape or cells.shape != y.shape:
        raise ValueError("Misaligned cell and cycle identifiers")
    signals = np.column_stack((y, members))
    adjustments = np.empty_like(signals)
    for cell in segments_for(cells, rows):
        bounds = [cell.start, *(1 + cell.start + np.flatnonzero(np.diff(rows[cell]) != 1)), cell.stop]
        for start, end in zip(bounds, bounds[1:]):
            part = signals[start:end]
            adjustments[start:end] = _linear_endpoint(part, block) - part
    # Ignore numerical noise on exactly constant or affine prefixes.
    votes = np.sign(np.where(np.abs(adjustments[:, 1:]) < 1e-12, 0., adjustments[:, 1:]))
    disagreement = np.clip(1. - np.abs(votes @ weights), 0., 1.)
    return adjustments[:, 0], disagreement


def apply(prediction, members, weights, cells, rows, plan):
    if plan == IDENTITY:
        return np.asarray(prediction, dtype=float).copy()
    if plan["gate"] not in ("uniform", "disagreement"):
        raise ValueError("Unknown observation weighting")
    adj, disagreement = innovations(prediction, members, weights, cells, rows, plan["block"])
    gain = disagreement if plan["gate"] == "disagreement" else 1.
    return prediction + plan["strength"] * gain * adj


def select(prediction, members, weights, cells, rows, truth):
    """Require both pooled errors to improve and a battery-paired one-SE benefit."""
    base = summarize(cells, truth, prediction)[1][METRICS].to_numpy()
    reference = np.array(pooled_scores(truth, prediction))
    best_plan, best_risk = IDENTITY.copy(), 0.
    table = [dict(**IDENTITY, risk=0., rmse_pp=reference[0], mape_pct=reference[1])]
    for block in BLOCKS:
        adj, disagreement = innovations(prediction, members, weights, cells, rows, block)
        for gate, gain in (("uniform", 1.), ("disagreement", disagreement)):
            for strength in STRENGTHS:
                estimate = prediction + strength * gain * adj
                pooled = np.array(pooled_scores(truth, estimate))
                errors = summarize(cells, truth, estimate)[1][METRICS].to_numpy()
                risk = paired_risk(errors, base)
                plan = dict(block=block, gate=gate, strength=strength)
                table.append(dict(**plan, risk=risk, rmse_pp=pooled[0], mape_pct=pooled[1]))
                if risk < best_risk - 1e-10 and (pooled < reference).all():
                    best_plan, best_risk = plan, risk
    return best_plan, table
