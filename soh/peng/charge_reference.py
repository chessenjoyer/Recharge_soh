"""Replay the released Peng ensemble alongside its constituent forecasts."""

import json

import numpy as np
import pandas as pd

from soh.blend_selection import mix
from soh.constants import PROCESSED_RESULTS
from soh.peng import additive_gp, bias, damage_filter
from soh.peng.data import read_cells
from soh.peng.ensemble import component_count, layout, trend
from soh.peng.history import lag_corrected_level
from soh.peng.run_data import row_index


def components(plan):
    """Return model weights before calibration and filtering."""
    if plan["selected"] == additive_gp.NAME:
        return plan[additive_gp.NAME]["weights"]
    return plan["base"]["weights"]


def postprocess(values, frame, config):
    """Apply Holt, lag correction, then the damage filter using each cell's observed prefix."""
    rows, segments = layout(frame)
    forecast = trend(np.asarray(values), rows, segments, config.get("holt_span", 1))
    if config.get("lag_correction"):
        forecast = lag_corrected_level(forecast, rows, segments, **config["lag_correction"])
    return damage_filter.apply(forecast, rows, segments, config.get("damage_filter"))


def _causal_filters(plan):
    config = {"holt_span": plan["base"]["span"]}
    if plan["selected"] == "temporal":
        config["lag_correction"] = {k: plan["temporal"][k] for k in ("span", "downward_only")}
    return config


def _calibration(group, plan, predictors, splits):
    pieces = []
    for source, query, seed, manifest in splits:
        idx = row_index(query)
        pieces.append(bias.proposals(source, query, group, seed, manifest, predictors.loc[idx], plan["base"]))
    return pd.concat(pieces, verify_integrity=True).loc[predictors.index]


def reference(group, plan, frame, splits, *, calibration=None):
    """Reproduce the estimate before damage filtering, excluding query targets."""
    predictors = frame.drop(columns="target")
    if plan["selected"] == "bias":
        if calibration is None:
            calibration = _calibration(group, plan, predictors, splits)
        # proposals() already applies Holt smoothing.
        return bias.predict(calibration, plan["bias"]).to_numpy()
    return postprocess(mix(predictors, components(plan)), predictors, _causal_filters(plan))


class CurrentEnsemble:
    """Peng models and filters for validation and test predictions."""

    def __init__(self):
        self.anchors = json.loads((PROCESSED_RESULTS / "peng_physics_final/plans.json").read_bytes())
        self.filters = json.loads((PROCESSED_RESULTS / "peng_damage_filter/plans.json").read_bytes())

    def _active(self, group, frame):
        plan = self.anchors[group.name]
        weights = dict(components(plan))
        frame = frame.loc[:, ["target", *weights]].copy()
        processing = _causal_filters(plan)
        params = self.filters[group.name]["params"]
        if params:
            processing["damage_filter"] = params
        pred = postprocess(mix(frame, weights), frame, processing)
        if not np.isfinite(pred).all():
            raise ValueError(f"Incomplete ensemble forecasts in {group.name}")
        recipe = {"weights": weights, "model_count": component_count(weights), "postprocessing": processing}
        return frame, pred, recipe

    def validation(self, group):
        weights = components(self.anchors[group.name])
        frame = group.validation_frame(weights, additive_gp.predictions)
        return self._active(group, frame)

    def test(self, group, *, historical_comparison=False):
        """Enable historical_comparison to reproduce the archived age calibration."""
        plan = self.anchors[group.name]
        replay_age = historical_comparison and plan["selected"] == "bias"
        if replay_age:
            heldout = read_cells(group.test_paths, group.roster, group.api)
            contexts = json.loads((group.reference / "contexts.json").read_bytes())
        for seed, frame, _ in group.test_frames(components(plan), additive_gp.predictions):
            frame, pred, _ = self._active(group, frame)
            if replay_age:
                pred = reference(group, plan, frame, [(group.train, heldout, seed, contexts[str(seed)])])
                pred = postprocess(pred, frame, {"damage_filter": self.filters[group.name]["params"]})
            yield seed, frame, pred
