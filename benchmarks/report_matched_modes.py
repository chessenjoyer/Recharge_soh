"""Publish the complete paired Liu-split ablation and rescore it on Liu checkpoint keys."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.compare_articles import compare_blends
from soh.metrics import summarize
from soh.constants import MAX_ENSEMBLE_MODELS, SOH_SEARCH_MODES, TABLE71_BLENDS_NAMES


def export(run, liu, output):
    plan = json.loads((run / "run.json").read_bytes())
    if set(plan["groups"]) != set(TABLE71_BLENDS_NAMES) or plan["mode"] != "all" or not plan["blend"]:
        raise ValueError("Expected all 11 groups and all three modes with validation blends")
    fits = pd.read_csv(run / "summary.csv").set_index(["group", "mode", "role"], verify_integrity=True)
    if len(fits) != 2 * len(plan["groups"]) * len(SOH_SEARCH_MODES):
        raise ValueError("Incomplete single model or blend coverage")
    audit = pd.read_csv(run / "prefix_audit.csv")
    if audit.online_rows_changed.ne(0).any() or audit.duplicated(["group", "cell", "prefix_fraction"]).any():
        raise ValueError("Online features changed under prefix truncation or duplicate audit rows")
    results = []
    components = []
    for group in plan["groups"]:
        reference = None
        for mode in SOH_SEARCH_MODES:
            folder = run / group / mode
            settings = json.loads((folder / "selection.json").read_bytes())
            weights = {k: v["weight"] for k, v in settings["blend"]["members"].items()}
            if not 1 <= len(weights) <= MAX_ENSEMBLE_MODELS or min(weights.values()) <= 0 or not np.isclose(sum(weights.values()), 1):
                raise ValueError(f"{group}/{mode}: invalid convex weights")
            for model, w in weights.items():
                components.append(dict(group=group, mode=mode, model=model, weight=w))
            for role, filename in (("selected", "test_predictions.csv"), ("blend", "blend_test_predictions.csv")):
                pred = pd.read_csv(folder / filename).set_index(["cell", "cycle"], verify_integrity=True).sort_index()
                if reference is None:
                    reference = pred.target
                pd.testing.assert_series_equal(reference, pred.target)
                cells = pred.index.get_level_values("cell")
                if set(cells) != set(settings["test_cells"]):
                    raise ValueError(f"{group}/{mode}: wrong held-out cells")
                for fold in settings["validation_folds"]:
                    if set(cells) & (set(fold["train_cells"]) | set(fold["validation_cells"])):
                        raise ValueError(f"{group}/{mode}: a test cell occurred in development")
                metric, _ = summarize(cells.to_numpy(), pred.target.to_numpy(), pred.prediction.to_numpy())
                record = fits.loc[group, mode, role]
                for key, val in metric.items():
                    np.testing.assert_allclose(val, record[key], rtol=0, atol=1e-6)
                results.append(dict(group=group, mode=mode, role=role, model=record.model, test_cells=len(set(cells)), **metric))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / "matched_modes.csv", index=False)
    pd.DataFrame(components).to_csv(output / "matched_weights.csv", index=False)
    compare_blends(liu, run).to_csv(output / "matched_liu_checkpoint.csv", index=False)
    plan["prefix_checks"] = len(audit)
    plan["online_rows_changed"] = int(audit.online_rows_changed.sum())
    (output / "matched_protocol.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "liu", "output"):
        p.add_argument("--" + arg, required=True, type=Path)
    args = p.parse_args()
    export(args.run, args.liu, args.output)
