"""Alignment and causal filtering of ordered Peng cell trajectories."""

from scipy.signal import lfilter
import numpy as np


KEY = ["cell", "original_row"]


def ema(x, span):
    alpha = 2 / (1 + span)
    return lfilter([alpha], [1., alpha - 1], x - x[0], axis=0) + x[0]


def align(frame, index, y):
    frame = frame.set_index(KEY, verify_integrity=True)
    if index.has_duplicates or len(frame) != len(index) or not index.isin(frame.index).all():
        raise ValueError("Different evaluation keys")
    frame = frame.loc[index]
    np.testing.assert_allclose(frame.target, y, atol=1e-8, rtol=0)
    return frame


def smoothed(values, segments, span):
    if span == 1:
        return values
    result = np.empty_like(values)
    for sl in segments:
        fast = ema(values[sl], span)
        # Half of the double-EMA correction reduces lag on a declining trajectory.
        result[sl] = fast + .5 * (fast - ema(fast, span))
    return result


def segments_for(cells, rows):
    starts = np.r_[0, np.flatnonzero(cells[1:] != cells[:-1]) + 1, len(cells)]
    slices = [slice(a,b) for a,b in zip(starts[:-1], starts[1:])]
    if len(slices) != len(np.unique(cells)) or any(np.any(np.diff(rows[s]) <= 0) for s in slices):
        raise ValueError("Expected ordered, contiguous observations per battery")
    return slices


def lag_corrected_level(prediction, rows, segments, span, downward_only):
    """Compensate EMA lag using only the observed prefix of each uninterrupted run."""
    if span == 1:
        return prediction
    result = np.empty_like(prediction, dtype=float)
    for cell in segments:
        breaks = np.flatnonzero(np.diff(rows[cell]) != 1) + cell.start + 1
        bounds = [cell.start, *breaks, cell.stop]
        for start, end in zip(bounds, bounds[1:]):
            level = ema(prediction[start:end], span)
            drift = level - ema(level, span)
            result[start:end] = level + (np.minimum(drift, 0) if downward_only else drift)
    return result


def track_model_changes(anchor, physical, rows, segments, span):
    """Track physical changes between observations; correct the level using the anchor."""
    result = np.empty_like(physical, dtype=float)
    for cell in segments:
        cuts = np.flatnonzero(np.diff(rows[cell]) != 1) + cell.start + 1
        bounds = [cell.start, *cuts, cell.stop]
        for start, end in zip(bounds, bounds[1:]):
            part = slice(start, end)
            result[part] = physical[part] + ema(anchor[part] - physical[part], span)
    return result
