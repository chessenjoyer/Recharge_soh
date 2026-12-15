"""Select a Peng ensemble using validation trajectories only."""

import json

from soh.blend_selection import mix
from soh.constants import MAX_ENSEMBLE_MODELS
from soh.metrics import summarize
from soh.peng.charge_blend import select_weights
from soh.peng.charge_reference import postprocess
from soh.peng.cnn_forecasts import CNN
from soh.peng.ensemble import component_count
from soh.peng.evaluation import paired_risk


METRICS = ["rmse_pp", "mape_pct"]


def choose(frame, incumbent, current_recipe):
    """Compare the original ensemble, refitted base models, and refits with CNNs on validation."""
    if "age_reference" in frame or "age_reference" in current_recipe["weights"]:
        raise ValueError("The archived age_reference is not an active ensemble component")
    cells = frame.index.get_level_values("cell").to_numpy()
    truth = frame.target.to_numpy()

    def errors(pred):
        return summarize(cells, truth, pred)[1][METRICS].to_numpy()

    baseline = errors(incumbent)
    original = dict(kind="incumbent", **current_recipe)
    rows = []
    options = []

    def record(pool, recipe, per_cell):
        risk = paired_risk(per_cell, baseline)
        allowed = recipe["model_count"] <= MAX_ENSEMBLE_MODELS
        rows.append(dict(pool=pool, allowed=allowed, models=recipe["model_count"],
                         rmse_pp=per_cell[:, 0].mean(), mape_pct=per_cell[:, 1].mean(), risk=risk,
                         weights=json.dumps(recipe["weights"], sort_keys=True),
                         postprocessing=json.dumps(recipe["postprocessing"], sort_keys=True)))
        if allowed:
            options.append((risk, pool, recipe))

    record("current", original, baseline)
    old_processing = current_recipe["postprocessing"]
    # Holt is linear. Applying it to each head lets us fit weights for the smoothed mix.
    for span in sorted({1, old_processing["holt_span"]}):
        holt = {"holt_span": span}
        features = frame.copy()
        if span != 1:
            for name in features.columns.drop("target"):
                features[name] = postprocess(frame[name].to_numpy(), frame, holt)
        filters = [holt]
        if span == old_processing["holt_span"] and old_processing != holt:
            filters.append(old_processing)
        for pool in ("legacy", "legacy_and_cnn"):
            candidates = features.drop(columns=list(CNN)) if pool == "legacy" else features
            weights = select_weights(candidates)
            for processing in filters:
                recipe = dict(kind="blend", weights=weights, model_count=component_count(weights),
                              postprocessing=processing)
                prediction = postprocess(mix(frame, weights), frame, processing)
                record(pool, recipe, errors(prediction))
    # Keep the original on ties. The legacy-only search isolates the effect of refitting weights.
    legacy_options = [option for option in options if option[1] != "legacy_and_cnn"]
    _, _, best = min(options, key=lambda option: option[0])
    _, _, control = min(legacy_options, key=lambda option: option[0])
    return {"selected": best, "without_cnn": control}, rows
