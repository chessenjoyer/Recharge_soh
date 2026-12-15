"""Score the validation-selected shared XJTU ensemble on the original Peng test cells."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_pooled.protocol import GROUPS, KEY
from experiments.xjtu_pooled_physics.blend import OUT as ORIGINAL, PREVIOUS, SEEDS, load_predictions, predict
from soh.metrics import summarize

RESULTS = Path(__file__).parent / "results"
# SHA-256 of the validation selection (selection.json with LF line endings).
RECIPE_SHA256 = "5548e0f69223694a056584717afd3f7c8ddef00a6872affecdbd6ed6285906e6"


def locked_recipe():
    text = (RESULTS / "selection.json").read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != RECIPE_SHA256:
        raise ValueError("The selection differs from the published validation-only recipe")
    return json.loads(text)


def score(components, output):
    plan = locked_recipe()
    weights = plan["weights"]
    previous_plan = json.loads((ORIGINAL / "weights.json").read_bytes())["groups"]
    if any(previous_plan[g]["shared"] != weights for g in GROUPS):
        raise ValueError("The previous and selected ensembles must have identical shared weights")

    base = load_predictions(ORIGINAL, "test")
    archive = pd.read_csv(ORIGINAL / "blend_test.csv.gz").set_index(KEY, verify_integrity=True).sort_index()
    changed = pd.read_csv(components).set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(base.index, archive.index)
    pd.testing.assert_index_equal(base.index, changed.index)
    np.testing.assert_allclose(base.target, archive.target, atol=1e-12, rtol=0)
    changed_names = [m for m, version in plan["variants"].items() if version != "baseline"]
    expected = {f"{m}__s{s}" for m in changed_names for s in SEEDS}
    if set(changed) != expected or not np.isfinite(changed.to_numpy()).all():
        raise ValueError("Incomplete or unexpected refit predictions")
    if (base.target <= 0).any():
        raise ValueError("All test cycles must have a positive reference SoH")
    forecasts = base[["target"]].copy()
    for seed in SEEDS:
        suffix = f"__s{seed}"
        old = predict(base, weights, suffix)
        np.testing.assert_allclose(old, archive["shared" + suffix], atol=1e-12, rtol=0)
        forecasts["previous" + suffix] = old
        forecasts["selected" + suffix] = sum(
            weight * (changed if name in changed_names else base)[name + suffix].to_numpy()
            for name, weight in weights.items()
        )

    roster = json.loads((PREVIOUS / "plan.json").read_bytes())["batteries"]
    group_rows, cell_rows = [], []
    for group in GROUPS:
        frame = forecasts.xs(group, level="group")
        cells = frame.index.get_level_values("cell")
        if set(cells) != set(roster[group]["test"]) or set(cells) & set(roster[group]["development"]):
            raise ValueError(f"Unexpected test batteries in {group}")
        for seed in SEEDS:
            row = dict(group=group, seed=seed, cells=cells.nunique(), cycles=len(frame))
            for model in ("previous", "selected"):
                stats, individual = summarize(cells, frame.target.to_numpy(), frame[f"{model}__s{seed}"].to_numpy())
                row[model + "_rmse_pp"] = stats["macro_rmse_pp"]
                row[model + "_mape_pct"] = stats["macro_mape_pct"]
                cell_rows.append(individual.assign(group=group, seed=seed, model=model))
            group_rows.append(row)
    per_seed = pd.DataFrame(group_rows)
    comparison = per_seed.drop(columns="seed").groupby("group").median().loc[list(GROUPS)]
    if comparison.cells.sum() != 13 or comparison.cycles.sum() != 5587:
        raise ValueError("Unexpected test set size")
    comparison[["cells", "cycles"]] = comparison[["cells", "cycles"]].astype(int)
    previous_scores = pd.read_csv(ORIGINAL / "comparison.csv").set_index("group").loc[list(GROUPS)]
    for metric in ("rmse_pp", "mape_pct"):
        np.testing.assert_allclose(comparison["previous_" + metric], previous_scores["shared_" + metric], atol=1e-10, rtol=0)
        comparison["gain_pct_" + metric] = 100 * (1 - comparison["selected_" + metric] / comparison["previous_" + metric])
    output.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output / "heldout_comparison.csv")
    per_seed.to_csv(output / "heldout_by_seed.csv", index=False)
    pd.concat(cell_rows, ignore_index=True).to_csv(output / "heldout_by_cell.csv", index=False)
    forecasts.to_csv(output / "heldout_predictions.csv.gz", compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--components", type=Path, default=RESULTS / "selected_components_test.csv.gz")
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    score(args.components, args.output)
