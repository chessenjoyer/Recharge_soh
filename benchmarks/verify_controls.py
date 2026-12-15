"""Quantify drift after retraining the released controls on identical keys."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from soh.constants import PROCESSED_RESULTS

ARCH = "architecture_search/"
CONTROLS = {
    "scaler": ("modes.csv", ARCH + "mode_ablation.csv", "group sensor_protocol age_protocol"),
    "original": ("metrics_by_seed.csv", ARCH + "peng_pipeline_online_by_seed.csv", "unit seed role"),
    "causal": ("by_seed.csv", ARCH + "peng_causal_by_seed.csv", "unit seed"),
    "penalty": ("by_seed.csv", ARCH + "peng_causal_physics_by_seed.csv", "unit seed model"),
    "views": ("by_seed.csv", ARCH + "peng_tabpfn_views_by_seed.csv", "unit seed model"),
    "liu": ("liu.csv", "full_refit/liu.csv", "label"),
    "yohannes": ("yohannes_recharge/comparison.csv", "full_refit/yohannes.csv", "model regime"),
}


def compare(name, root):
    generated, published, keys = CONTROLS[name]
    def load(p):
        return pd.read_csv(p).set_index(keys.split(), verify_integrity=True).sort_index()
    fresh, reference = load(root / generated), load(PROCESSED_RESULTS / published)
    pd.testing.assert_index_equal(fresh.index, reference.index)
    cols = {"liu": ("recharge_rmse", "recharge_mape"), "yohannes": ("rmse", "mape")}.get(
        name, ("macro_rmse_pp", "macro_mape_pct"))
    differences = (fresh[list(cols)] - reference[list(cols)]).abs()
    if not np.isfinite(differences).all().all():
        raise ValueError(f"{name}: non-finite or missing metric")
    for counts in ("scored_rows", "test_cells", "test_rows", "matched_cycles", "test_batteries", "train_rows", "context"):
        if counts in reference:
            pd.testing.assert_series_equal(fresh[counts], reference[counts], check_dtype=False)
    rmse, mape = differences.max()
    return dict(control=name, rows=len(reference), max_rmse_change_pp=rmse, max_mape_change_pct=mape,
                reproduced_within_1e_6=max(rmse,mape) <= 1e-6, reference=published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in CONTROLS:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = pd.DataFrame([compare(name, getattr(args,name)) for name in CONTROLS])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))
