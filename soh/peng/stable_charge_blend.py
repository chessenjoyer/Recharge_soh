"""CNN weight selection with fixed ratios among retained baseline models."""

import numpy as np

from soh.blend_selection import mix
from soh.constants import MAX_ENSEMBLE_MODELS
from soh.metrics import summarize
from soh.peng.charge_reference import postprocess
from soh.peng.ensemble import component_count
from soh.peng.evaluation import paired_risk


CNN = ("cnn_transformer", "cnn_cbam_transformer")
METRICS = ["rmse_pp", "mape_pct"]


def candidate_weights(original):
    """Yield baseline weights first, then allocate 1–100% to one CNN or split it equally between two."""
    if component_count(original) > MAX_ENSEMBLE_MODELS or set(original).intersection(CNN):
        raise ValueError("Expected an incumbent of at most five baseline models")
    yield dict(original)
    for heads in [(CNN[0],), (CNN[1],), CNN]:
        retained = dict(original)
        while component_count(retained) + len(heads) > MAX_ENSEMBLE_MODELS:
            smallest = min(retained, key=lambda name: (retained[name], name))
            del retained[smallest]
        total = sum(retained.values())
        for percent in range(1, 101):
            alpha = percent / 100
            weights = {k: (1 - alpha) * w / total for k, w in retained.items()} if percent < 100 else {}
            weights.update({k: alpha / len(heads) for k in heads})
            yield weights


def prefer_stable(errors, weights):
    """Choose the smallest CNN share within one paired standard error of the minimum."""
    scales = errors[0].mean(axis=0).clip(min=1e-12)
    losses = (errors / scales).mean(axis=2)  # candidate x validation battery
    best = losses.mean(axis=1).argmin()
    gap = losses - losses[best]
    se = gap.std(axis=1, ddof=1) / np.sqrt(gap.shape[1])
    eligible = np.flatnonzero(gap.mean(axis=1) <= se + 1e-12)
    return min(eligible, key=lambda i: (sum(weights[i].get(k, 0.) for k in CNN),
                                        component_count(weights[i]), losses[i].mean(), i))


def select_stable(frame, recipe, folds):
    """Keep the CNN blend only if it reduces paired risk on held-out folds."""
    ids = frame.index.get_level_values("cell").to_numpy()
    cells = np.unique(ids)
    heldout_cells = [list(fold["valid"]) for fold in folds]
    if (len(heldout_cells) < 2 or any(not f or len(cells)-len(f) < 2 for f in heldout_cells)
            or sorted(cell for fold in heldout_cells for cell in fold) != list(cells)):
        raise ValueError("Meta-validation folds must partition these cells and leave two or more for fitting")
    weights = list(candidate_weights(recipe["weights"]))
    processing = recipe["postprocessing"]
    errors = []
    for w in weights:
        p = postprocess(mix(frame, w), frame, processing)
        _, detail = summarize(ids, frame.target.to_numpy(), p)
        errors.append(detail.set_index("cell").loc[cells, METRICS].to_numpy())
    errors = np.stack(errors)
    heldout = []
    fold_risks, fold_baselines = [], []
    for i, fold in enumerate(heldout_cells):
        valid = np.isin(cells, fold)
        chosen = prefer_stable(errors[:, ~valid], weights)
        fold_risks.append(errors[chosen, valid].mean(axis=0))
        fold_baselines.append(errors[0, valid].mean(axis=0))
        for cell, current, proposed in zip(cells[valid], errors[0, valid], errors[chosen, valid], strict=True):
            heldout.append(dict(fold=i, cell=cell, cnn_share=sum(weights[chosen].get(k,0.) for k in CNN),
                                current_rmse=current[0], current_mape=current[1],
                                proposed_rmse=proposed[0], proposed_mape=proposed[1]))
    # Skip relative risks with a zero denominator.
    baseline = np.stack(fold_baselines)
    risk = 0. if np.any(baseline.mean(axis=0) == 0) else paired_risk(np.stack(fold_risks), baseline)
    proposal = prefer_stable(errors, weights)
    accepted = int(proposal) if risk < -1e-12 else 0
    return dict(weights=weights[accepted], before_gate=weights[proposal], fold_risk=risk,
                postprocessing=processing), heldout
