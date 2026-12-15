"""Causal smoothing and component budgets for Peng ensembles."""

import numpy as np
from scipy.signal import lfilter

from soh.blend_selection import mix
from soh.metrics import summarize
from soh.peng.evaluation import paired_risk
from soh.constants import MAX_ENSEMBLE_MODELS
from soh.peng.history import KEY, segments_for


def layout(frame):
    ids, rows = [frame.index.get_level_values(k).to_numpy() for k in KEY]
    return rows, segments_for(ids, rows)


def trend(values, rows, segments, span):
    """Restart the damped Holt filter at each new cell or gap in cycle numbers."""
    if span == 1:
        return values
    alpha, damping = 2. / (1 + span), .9
    beta = alpha * alpha / 2
    # Second-order recurrence for Holt's level and damped slope.
    a1 = 1 - alpha + damping * (1 - beta)
    a2 = damping * (1 - alpha)
    result = np.empty_like(values, dtype=float)
    for seg in segments:
        cuts = np.r_[0, 1 + np.flatnonzero(np.diff(rows[seg]) != 1), seg.stop-seg.start]
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            part = slice(seg.start+lo, seg.start+hi)
            x = values[part]
            result[part] = x[0] + lfilter([alpha, damping*(beta-alpha)], [1., -a1, a2], x-x[0])
    return result


def component_count(weights):
    """Count TabM and trajectory_radial as two components each."""
    return sum(2 if name.startswith("tabm_") or name == "trajectory_radial" else 1 for name in weights)


def update_weights(original, name, share):
    """Allocate a share to one candidate, preserving weight ratios among the retained models."""
    if share == 1:
        return {name: 1.}
    weights = dict(original)
    weights.setdefault(name, 0.)
    while component_count(weights) > MAX_ENSEMBLE_MODELS:
        del weights[min((k for k in weights if k != name), key=weights.get)]
    total = sum(weights.values())
    weights = {k: (1-share)*v/total for k, v in weights.items()}
    weights[name] += share
    return weights


SHARES = (.025, .05, .1, .2, .35, .5, 1.)


def cell_scores(frame, weights, span):
    rows, segments = layout(frame)
    forecast = trend(mix(frame, weights), rows, segments, span)
    return summarize(frame.index.get_level_values("cell").to_numpy(), frame.target.to_numpy(), forecast)


def select_share(frame, base, candidate):
    """Choose the share with the lowest paired risk on held-out cells."""
    _, cells = cell_scores(frame, base["weights"], base["span"])
    baseline = cells[["rmse_pp", "mape_pct"]].to_numpy()
    best = dict(weights=base["weights"], span=base["span"], share=0., risk=0.)
    for share in SHARES:
        weights = update_weights(base["weights"], candidate, share)
        _, scores = cell_scores(frame, weights, base["span"])
        assert scores.cell.equals(cells.cell)
        errors = scores[["rmse_pp", "mape_pct"]].to_numpy()
        risk = paired_risk(errors, baseline)
        if risk < best["risk"] - 1e-10:
            best = dict(weights=weights, span=base["span"], share=share, risk=risk)
    return best
