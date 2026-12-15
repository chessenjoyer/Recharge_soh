"""Charge kernel weights for Yohannes ensembles."""

import numpy as np

from soh.metrics import pooled_scores


SHARES = (0.1, 0.25, 0.5)
KERNEL = "charge_kernel"


def candidates(base_weights):
    """Yield the full baseline, then combine the kernel with up to four baseline models."""
    if not base_weights or len(base_weights) > 5 or KERNEL in base_weights:
        raise ValueError("Expected an existing ensemble with at most five components")
    if any(w <= 0 or not np.isfinite(w) for w in base_weights.values()) or not np.isclose(sum(base_weights.values()), 1):
        raise ValueError("Ensemble weights must be positive and sum to one")
    yield 0.0, dict(base_weights)
    top = sorted(base_weights, key=lambda name: (-base_weights[name], name))[:4]
    retained = {name: base_weights[name] for name in top}
    total = sum(retained.values())
    for share in SHARES:
        weights = {name: (1 - share) * weight / total for name, weight in retained.items()}
        weights[KERNEL] = share
        yield share, weights


def blend(frame, weights, kernel=None):
    """Compute the weighted sum. Only blends containing the kernel need its predictions."""
    result = np.zeros(len(frame), dtype=float)
    for name, weight in weights.items():
        if name == KERNEL:
            if kernel is None or np.shape(kernel) != (len(frame),):
                raise ValueError("Kernel predictions must align with the evaluation rows")
            result += weight * kernel
        else:
            result += weight * frame[name].to_numpy(dtype=float)
    return result


def select(frame, kernel, base_weights):
    """Minimize normalized validation error among blends that improve both RMSE and MAPE."""
    rows = []
    for share, weights in candidates(base_weights):
        rmse, mape = pooled_scores(frame.target, blend(frame, weights, kernel))
        rows.append(dict(share=share, weights=weights, val_rmse=rmse, val_mape=mape))
    baseline = rows[0]
    eligible = [r for r in rows[1:] if r['val_rmse'] < baseline['val_rmse'] and r['val_mape'] < baseline['val_mape']]
    if not eligible or baseline['val_rmse'] == 0 or baseline['val_mape'] == 0:
        return baseline, rows
    best = min(eligible, key=lambda r: (r['val_rmse'] / baseline['val_rmse'] + r['val_mape'] / baseline['val_mape'], r['share']))
    return best, rows
