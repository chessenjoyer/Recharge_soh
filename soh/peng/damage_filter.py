"""Causal filter separating a nonincreasing level and a relaxing signed deviation."""
import numpy as np


def states(signal, rows, segments, damage, gain, retention, monotone=True):
    p = np.asarray(signal, float)
    level = np.empty_like(p)
    reversible = np.empty_like(p)
    for cell in segments:
        for i in range(cell.start, cell.stop):
            if i == cell.start or rows[i] != rows[i-1] + 1:
                level[i], reversible[i] = p[i], 0.
                continue
            resting = retention * reversible[i-1]
            innovation = p[i] - (level[i-1] + resting)
            drop = damage * (max(-innovation, 0.) if monotone else -innovation)
            level[i] = level[i-1] - drop
            reversible[i] = resting + gain * (innovation + drop)
    return level, reversible


def apply(signal, rows, segments, params, *, monotone=True):
    if params is None:
        return signal
    level, reversible = states(signal, rows, segments, **params, monotone=monotone)
    return level + reversible


def gain_matched_ema(signal, rows, segments, params):
    """EMA control with the same observation gain and trajectory resets."""
    if params is None:
        return signal
    result = np.asarray(signal, float).copy()
    for cell in segments:
        for i in range(cell.start + 1, cell.stop):
            if rows[i] == rows[i-1] + 1:
                result[i] = result[i-1] + params["gain"] * (signal[i] - result[i-1])
    return result
