"""Combine existing charge models conditionally on the current ensemble estimate."""

import numpy as np

from soh.blend_selection import mix
from soh.metrics import pooled_scores, summarize
from soh.peng.charge_reference import postprocess
from soh.peng.evaluation import paired_risk


METRICS = ["rmse_pp", "mape_pct"]
CONTROL = {"expert": "", "region": "all", "share": 0.0}


def gate(level, region):
    if region == "all":
        return np.ones_like(level)
    low = np.clip((0.925 - level) / 0.05, 0.0, 1.0)
    if region == "below":
        return low
    if region == "above":
        return 1.0 - low
    raise ValueError(f"Unknown SoH region: {region}")


def forecasts(frame, recipe):
    """Filter each expert on its own cell history before computing its correction."""
    weights = recipe["weights"]
    features = frame.loc[:, list(weights)]
    config = recipe["postprocessing"]
    current = postprocess(mix(features, weights), features, config)
    experts = {name: postprocess(features[name].to_numpy(), features, config) for name in weights}
    experts["median"] = np.median(np.column_stack(list(experts.values())), axis=1)
    return current, experts


def apply(current, experts, plan):
    if plan["share"] == 0:
        return current.copy()
    delta = experts[plan["expert"]] - current
    return current + plan["share"] * gate(current, plan["region"]) * delta


def select(frame, recipe):
    current, experts = forecasts(frame, recipe)
    ids = frame.index.get_level_values("cell").to_numpy()
    y = frame.target.to_numpy()
    baseline = summarize(ids, y, current)[1][METRICS].to_numpy()
    reference = np.asarray(pooled_scores(y, current))
    best, best_risk = CONTROL.copy(), 0.0
    rows = []
    for expert in experts:
        for region in ("all", "below", "above"):
            for share in (0.25, 0.5, 0.75):
                choice = dict(expert=expert, region=region, share=share)
                prediction = apply(current, experts, choice)
                pooled = np.asarray(pooled_scores(y, prediction))
                per_cell = summarize(ids, y, prediction)[1][METRICS].to_numpy()
                risk = paired_risk(per_cell, baseline)
                rows.append(dict(**choice, rmse_pp=pooled[0], mape_pct=pooled[1], risk=risk))
                if (pooled < reference).all() and risk < best_risk - 1e-10:
                    best, best_risk = choice, risk
    rows.insert(0, dict(**CONTROL, rmse_pp=reference[0], mape_pct=reference[1], risk=0.))
    return best, rows
