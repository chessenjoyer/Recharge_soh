"""Calibrate frozen SOH ensembles using only battery-disjoint development predictions."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from soh.liu.pikan_all_blend_subsets import evaluate_forecasts
from soh.liu.pikan_group_ensembles import candidate_predictions, context, write_json
from soh.liu.pikan_table71_filters import apply_filter
from soh.liu.pikan_validation_upgrade import development, soft_predictions
from soh.liu.pikan_causal_blend_search import profiles, scoreable
from soh.liu.pikan_xjtu_batch_improvement import weighted_forecast
from soh.constants import (
    CROSS_DATASET_CALIBRATION_CONTROLS as CONTROLS,
    CROSS_DATASET_CALIBRATION_GROUPS as GROUPS,
    CROSS_DATASET_CALIBRATION_OUT as OUT,
    CROSS_DATASET_CALIBRATION_PROTOCOL as PROTOCOL,
    CROSS_DATASET_CALIBRATION_VARIANTS as VARIANTS,
    VALIDATION_UPGRADE_OUT as SOURCE,
    VALIDATION_UPGRADE_SOFT_OPT as SOFT_OPT,
)


def fit(frame, development_prediction, test_prediction, x, z, device):
    residual = frame.target.to_numpy(dtype=np.float32) - development_prediction
    offset = float(pd.Series(residual).groupby(frame.cell).median().median())
    columns = [0, 1, 4, 5, 8, 9, 12, 13, 16]
    x = np.column_stack([development_prediction, x[:, columns]])
    z = np.column_stack([test_prediction, z[:, columns]])
    take = []
    for ids in frame.groupby("cell", sort=False).indices.values():
        take.extend(ids[np.linspace(0, len(ids) - 1, min(PROTOCOL["max_rows_per_cell"], len(ids)), dtype=int)])
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(x[take])
    fit_x, held_x = imputer.transform(x[take]), imputer.transform(z)
    scaler = StandardScaler().fit(fit_x)
    matrix = torch.as_tensor(np.clip(scaler.transform(fit_x), -6, 6), dtype=torch.float32, device=device)
    held = torch.as_tensor(np.clip(scaler.transform(held_x), -6, 6), dtype=torch.float32, device=device)
    y = torch.as_tensor(residual[take], dtype=torch.float32, device=device)
    torch.manual_seed(PROTOCOL["seed"])
    estimator = nn.Sequential(nn.Linear(matrix.shape[1], 24), nn.Tanh(), nn.Linear(24, 12), nn.Tanh(),
                              nn.Linear(12, 1), nn.Tanh()).to(device)
    nn.init.zeros_(estimator[-2].weight)
    nn.init.zeros_(estimator[-2].bias)
    opt = torch.optim.AdamW(estimator.parameters(), lr=.0015, weight_decay=.03)
    limit = PROTOCOL["adjustment_limit"]
    for _ in range(PROTOCOL["epochs"]):
        for ids in torch.randperm(len(matrix), device=device).split(256):
            correction = limit * estimator(matrix[ids]).ravel()
            loss = F.smooth_l1_loss(correction, y[ids], beta=.005)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.inference_mode():
        estimates = torch.cat([estimator(chunk).ravel() for chunk in held.split(4096)]).cpu().numpy()
    return (test_prediction + np.clip(offset, -limit, limit),
            test_prediction + PROTOCOL["shrink"] * limit * estimates)


def protocol_for(label):
    payload = (SOURCE / label / "selection.json").read_bytes()
    recipe = dict.fromkeys([*CONTROLS, *(f"{variant}_{name}" for name in CONTROLS for variant in VARIANTS)])
    return dict(parent_sha256=hashlib.sha256(payload).hexdigest(), calibration=PROTOCOL,
                subsets=[dict(recipe=name, weights_pct={name: 100}) for name in recipe])


def test(label, payload, device):
    parent = SOURCE / label
    parent_payload = (parent / "selection.json").read_bytes()
    assert hashlib.sha256(parent_payload).hexdigest() == json.loads(payload)["parent_sha256"]
    source = json.loads(parent_payload)
    data, _, folds, original, _, _ = context(label)
    frame, models, _ = candidate_predictions(label, data, folds, original, save_ranking=False)
    snapshot = source["soft_opt"]
    raw = soft_predictions(parent, data, folds)[snapshot["snapshot"]]
    keep = scoreable(data)
    models[SOFT_OPT] = apply_filter(data, raw, snapshot["filter"])[keep]
    train, inputs, paths, nominal = development(label)
    pd.testing.assert_frame_equal(data, train, check_exact=True)
    held, test_inputs = profiles(paths, nominal, with_targets=False)
    pd.testing.assert_frame_equal(held, pd.read_csv(parent / "test_rows_without_labels.csv"), check_exact=True)
    assert set(held.cell).isdisjoint(data.cell)
    with np.load(parent / "base_predictions_without_labels.npz", allow_pickle=False) as cache:
        bank = dict(zip(cache["candidate_names"].tolist(), cache["base"].T, strict=True))
    weights = {row["recipe"]: row["weights_pct"] for row in source["subsets"]}
    predictions = {name: weighted_forecast(bank, weights[name]) for name in CONTROLS}
    for name in CONTROLS:
        oof = weighted_forecast(models, weights[name])
        calibrated = fit(frame, oof, predictions[name], inputs[keep], test_inputs["CatBoost_raw"], device)
        predictions.update({f"{variant}_{name}": val for variant, val in zip(VARIANTS, calibrated, strict=True)})
    folder = OUT / label
    evaluate_forecasts(label, tuple(predictions), payload, held, predictions, paths, folder)
    return pd.read_csv(folder / "all_subset_metrics.csv")


def run():
    digests = {}
    for label in GROUPS:
        folder = OUT / label
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "selection.json"
        lock = protocol_for(label)
        if path.exists():
            assert json.loads(path.read_text(encoding="utf-8")) == lock
        else:
            write_json(path, lock)
        digests[label] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = OUT / "frozen_selections.json"
    if manifest.exists():
        assert json.loads(manifest.read_text(encoding="utf-8")) == digests
    else:
        write_json(manifest, digests)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parts = []
    for label in GROUPS:
        path = OUT / label / "all_subset_metrics.csv"
        payload = (path.parent / "selection.json").read_bytes()
        part = pd.read_csv(path) if path.exists() else test(label, payload, device)
        assert part.locked_sha256.eq(digests[label]).all()
        parts.append(part)
    pd.concat(parts, ignore_index=True).to_csv(OUT / "comparison.csv", index=False)


def main():
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()


if __name__ == "__main__":
    main()
