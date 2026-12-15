"""Reconstruct fixed ensembles on held-out development cells from the Liu and Zhao protocols."""

import json

import numpy as np
import pandas as pd

from soh.constants import LIU_CHECKOUT, SoHArchitecture
from soh.cycle_data import InputScaler, cohort_files, online_cycles
from soh.metrics import pooled_scores, summarize
from soh.pgkan_protocol import online_split
from soh.soh_models import fit_model, predict_model


def verify_weights(recipe, reference):
    if set(recipe) != set(reference):
        raise ValueError(f"Different ensemble members: {recipe} / {reference}")
    np.testing.assert_allclose([recipe[k] for k in reference], list(reference.values()), atol=1e-10, rtol=0)


def add_neural_validation(valid, folder, widths):
    """Attach the saved per-cycle forecasts after checking each model's battery-macro errors."""
    curve = pd.read_csv(folder / "curve.csv").set_index(["family", "width"], verify_integrity=True)
    for name, width in widths.items():
        pred = np.load(folder / f"{name}_{width}_oof.npy", allow_pickle=False)
        metrics = summarize(valid.cell.to_numpy(), valid.target.to_numpy(), pred)[0]
        columns = ["macro_rmse_pp", "macro_mape_pct"]
        np.testing.assert_allclose([metrics[k] for k in columns], curve.loc[(name, width), columns], atol=2e-6, rtol=0)
        valid[name] = pred


def restore_oof(data, selection, folder, plan, kan, additional=None):
    """Fit missing heads on their original folds and mix the frozen predictions."""
    x, y, cells, cycles = data
    valid = pd.DataFrame(dict(cell=cells, cycle=cycles, target=y))
    members, weights = selection["blend"]["members"], plan["weights"]
    verify_weights({k: v["weight"] for k, v in members.items()}, plan["incumbent"])
    architectures = {name: SoHArchitecture(**members[name]["architecture"]) for name in weights
                     if name not in plan["widths"]}
    architectures.update(additional or {})
    seen = np.zeros(len(y), dtype=int)
    for fold in selection["validation_folds"]:
        train, val = (np.isin(cells, fold[k]) for k in ("train_cells", "validation_cells"))
        if not (train ^ val).all():
            raise ValueError(f"Invalid outer fold: {folder.name}")
        seen[val] += 1
        scaler = InputScaler.fit(x[train], "online")
        xt, xv = scaler.transform(x[train]), scaler.transform(x[val])
        for name, architecture in architectures.items():
            model = fit_model(architecture, xt, y[train], cells[train], epochs=selection["training_epochs"],
                              seed=selection["refit_seed"], device="cpu", kan=kan)
            valid.loc[val, name] = predict_model(model, xv)
    if not (seen == 1).all():
        raise ValueError(f"Missing or duplicate validation battery: {folder.name}")
    add_neural_validation(valid, folder, plan["widths"])
    prediction = sum(valid[name] * weight for name, weight in weights.items())
    keep = valid.target.notna() & valid.target.gt(0)
    return valid, pooled_scores(valid.target[keep], prediction[keep])


def oof_score(artifacts, group, folder, is_zhao, plan, kan, additional=None):
    """Load the held-out development rows for an archived Liu or Zhao recipe."""
    source = artifacts / LIU_CHECKOUT
    if is_zhao:
        names, _, nominal, selection = online_split(artifacts, group)
    else:
        train, test, nominal = cohort_files(group, source)
        names = [p.relative_to(source / "Data").as_posix() for p in train]
        heldout = {p.relative_to(source / "Data").as_posix() for p in test}
        base = artifacts / "soh_matched_modes_full_dec01" / group / "online"
        selection = json.loads((base / "selection.json").read_bytes())
        if set(selection["test_cells"]) != heldout or set(names) & heldout:
            raise ValueError(f"Unexpected test batteries: {group}")
    return restore_oof(online_cycles(names, source, nominal), selection, folder, plan, kan, additional)
