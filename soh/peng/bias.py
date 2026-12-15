"""Calibrate the frozen Peng online filter with source-only battery references."""

import numpy as np
import pandas as pd

from soh.blend_selection import mix
from soh.metrics import summarize
from soh.peng.data import source_folds, targets, training_context
from soh.peng.ensemble import trend
from soh.peng.evaluation import paired_risk
from soh.peng.run_data import row_index


METHODS = ("level", "age", "matched_age")
SHARES = (.1, .25, .5)


def prefix_median(x, size=5):
    """At t < size only the first t+1 observations are available."""
    return np.stack([np.median(x[:n], axis=0) for n in range(1, min(len(x), size)+1)])


def proposals(source, query, group, seed, manifest, frame, base_plan):
    if {c.cell_id for c in source}.intersection(c.cell_id for c in query):
        raise ValueError("Source and query batteries overlap")
    y = targets(source, group.nominal)
    sample, _ = training_context(group.api, y, seed, manifest)
    retained = np.zeros(len(y), dtype=bool)
    retained[sample] = True
    donor_curves, signatures = [], []
    start = 0
    for cell in source:
        part = slice(start, start+len(cell.X))
        keep = retained[part]
        if keep.any():
            donor_curves.append((np.flatnonzero(keep), y[part][keep]))
            signatures.append(np.median(cell.X[:5], axis=0))
        start = part.stop
    signatures = np.asarray(signatures)
    scale = np.subtract(*np.percentile(signatures, [75,25], axis=0))
    scale[scale < 1e-10] = np.inf
    result = []
    for cell in query:
        index = row_index([cell])
        p = mix(frame.loc[index], base_plan["weights"])
        p = trend(p, cell.rows, [slice(0, len(p))], base_plan["span"])
        age = np.arange(len(p))
        # Each historical donor contributes one curve, independently of its life length.
        curves = np.stack([np.interp(age, a, b) for a,b in donor_curves])
        median = np.median(curves, axis=0)
        change = prefix_median(median-p)[np.minimum(age, 4)]
        signature = prefix_median(cell.X)
        weights = []
        for z in signature:
            distances = np.mean(np.minimum(abs((signatures-z)/scale), 5), axis=1)
            w = np.exp(-distances / max(np.median(distances), .05))
            weights.append(w/w.sum())
        w = np.stack(weights)[np.minimum(age, 4)]
        matched = np.einsum("ij,ji->i", w, curves)
        result.append(pd.DataFrame(dict(base=p, level=change, age=median-p, matched_age=matched-p), index=index))
    return pd.concat(result, verify_integrity=True)


def evaluate(frame, pred):
    metrics, per_cell = summarize(frame.index.get_level_values("cell").to_numpy(), frame.target.to_numpy(), pred)
    return metrics, per_cell[["rmse_pp", "mape_pct"]].to_numpy()


def select(frame):
    base = frame.base.to_numpy()
    _, reference = evaluate(frame, base)
    best = dict(method="none", weight=0., risk=0.)
    for name in METHODS:
        for share in SHARES:
            _, scores = evaluate(frame, base + share*frame[name].to_numpy())
            risk = paired_risk(scores, reference)
            if risk < best["risk"]-1e-10:
                best = dict(method=name, weight=share, risk=risk)
    return best


def predict(frame, plan):
    return frame.base if plan["method"] == "none" else frame.base + plan["weight"]*frame[plan["method"]]


def validate(group, base):
    frame = group.validation_frame(base["weights"], lambda *args: {})
    parts = [proposals(src, q, group, 0, m, frame, base) for (src, q), m in
             zip(source_folds(group.train), group.folds, strict=True)]
    data = pd.concat(parts, verify_integrity=True).loc[frame.index].join(frame.target)
    plan = select(data)
    diagnostics = []
    for cell, df in data.groupby("cell"):
        error = (df.base - df.target).to_numpy() * 100
        corrected = (predict(df, plan) - df.target).to_numpy() * 100
        middle = len(error) // 2
        diagnostics.append(dict(
            group=group.name, cell=cell, rows=len(df),
            bias_pp=error.mean(), positive_fraction=np.mean(error > 0),
            first_half_bias_pp=error[:middle].mean(), last_half_bias_pp=error[middle:].mean(),
            base_rmse=np.sqrt(np.mean(error**2)), base_mape=np.mean(np.abs(error)/df.target),
            model_rmse=np.sqrt(np.mean(corrected**2)), model_mape=np.mean(np.abs(corrected)/df.target),
        ))
    return plan, pd.DataFrame(diagnostics)


def forecast(source, cells, group, seed, manifest, frame, base, plan):
    """Apply the validation-locked correction; query capacity is never loaded."""
    data = proposals(source, cells, group, seed, manifest, frame, base).loc[frame.index]
    return predict(data, plan).to_numpy()
