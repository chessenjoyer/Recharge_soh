"""Fit stacking weights on source OOF forecasts, then evaluate locked weights on Peng's test."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from soh.metrics import summarize
from soh.blend_selection import cell_bagged_weights
from soh.constants import MAX_ENSEMBLE_MODELS
from soh.peng.evaluation import paired_intervals


def freeze(folder):
    selection = json.loads((folder / "selection.json").read_bytes())
    path = folder / "oof_predictions.csv.gz"
    oof = pd.read_csv(path)
    valid = [cell for fold in selection["folds"] for cell in fold["valid"]]
    if (len(valid) != len(set(valid)) or set(valid) != set(oof.cell)
            or set(valid) & set(selection["test_cells"]) or oof.duplicated(["cell", "original_row"]).any()):
        raise ValueError(f"{folder.name}: inconsistent OOF keys or source/test overlap")
    models = sorted(selection["refit"])
    w = cell_bagged_weights(oof[models], oof.target, oof.cell)
    weights = {model: float(weight) for model, weight in zip(models, w, strict=True) if weight > 0}
    plan = dict(unit=folder.name, models=weights, oof_cells=len(valid), oof_rows=len(oof),
                oof_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    pair = sorted(weights, key=weights.get, reverse=True)[:2]
    if len(pair) == 2:
        errors = oof[pair].to_numpy() - oof.target.to_numpy()[:, None]
        mass = 1.0 / oof.groupby("cell").cell.transform("size").to_numpy()
        centred = errors - np.average(errors, weights=mass, axis=0)
        cov = (centred.T * mass) @ centred / mass.sum()
        denom = np.sqrt(np.prod(cov.diagonal()))
        plan["oof_top_pair"] = dict(models=pair, correlation=float(cov[0, 1] / denom) if denom > 0 else None,
                                    opposite_sign_fraction=float(np.average(errors.prod(axis=1) < 0, weights=mass)))
    return plan


def evaluate(folder, lock, seeds):
    test = pd.read_csv(folder / "test_predictions.csv.gz")
    weights = lock["models"]
    if (set(test.seed) != set(seeds) or test.duplicated(["seed", "cell", "original_row"]).any()
            or not 1 <= len(weights) <= MAX_ENSEMBLE_MODELS or min(weights.values()) <= 0
            or not np.isclose(sum(weights.values()), 1, rtol=0, atol=1e-10)):
        raise ValueError(f"{folder.name}: invalid prediction keys or weights")
    test["cell_stack"] = test[list(weights)].to_numpy() @ np.array(list(weights.values()))
    result, per_cell = [], []
    for seed, frame in test.groupby("seed"):
        for model in ("heldout_single", "heldout_blend", "cell_stack"):
            metric, by_cell = summarize(frame.cell.to_numpy(), frame.target.to_numpy(), frame[model].to_numpy())
            result.append(dict(unit=folder.name, seed=seed, model=model, **metric))
            per_cell.append(by_cell.assign(unit=folder.name, seed=seed, model=model))
    return result, per_cell


def compare_tabm(units, extended, previous, output):
    cell_scores = []
    index = ["cell", "original_row"]
    methods = ["new_greedy", "new_cell_bagged", "old_single", "old_cell_bagged", "old_greedy"]
    for unit in units:
        fresh = pd.read_csv(extended / unit / "test_predictions.csv.gz")
        prior = pd.read_csv(previous / unit / "test_predictions.csv.gz").set_index(index, verify_integrity=True).sort_index()
        if set(fresh.seed) != set(range(5)):
            raise ValueError(f"{unit}: expected five fitted contexts")
        for seed, frame in fresh.groupby("seed"):
            frame = frame.set_index(index, verify_integrity=True).sort_index()
            pd.testing.assert_index_equal(prior.index, frame.index)
            np.testing.assert_allclose(prior.target, frame.target, atol=2e-8, rtol=0)
            frame["prior_causal"] = prior[f"seed_{seed}"]
            for name in [*methods, "prior_causal"]:
                _, scores = summarize(frame.index.get_level_values("cell").to_numpy(), frame.target.to_numpy(), frame[name].to_numpy())
                cell_scores.append(scores.assign(unit=unit, model=name, seed=seed))
    data = pd.concat(cell_scores, ignore_index=True)
    rows = []
    for method in ("new_greedy", "new_cell_bagged"):
        for baseline in ("old_single", method.replace("new_", "old_"), "prior_causal"):
            rows.append(paired_intervals(data, models=[method], reference=baseline))
    pd.concat(rows, ignore_index=True).to_csv(output / "tabm_paired_intervals.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true", help="Write the OOF selection without loading test predictions")
    parser.add_argument("--compare-tabm", type=Path, help="Evaluate the frozen extended blends against their controls")
    parser.add_argument("--previous", type=Path, help="Previously released, freshly retrained causal control")
    args = parser.parse_args()
    protocol = json.loads((args.run / "protocol.json").read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    if args.compare_tabm or args.previous:
        if not (args.compare_tabm and args.previous) or args.freeze_only:
            parser.error("Paired comparison requires both --compare-tabm and --previous")
        compare_tabm(protocol["units"], args.compare_tabm, args.previous, args.output)
        return
    # Complete and persist model selection for every unit before opening test predictions.
    plans = [freeze(args.run / unit) for unit in protocol["units"]]
    lock = args.output / "peng_cell_weights.json"
    data = json.dumps(plans, indent=2) + "\n"
    if lock.exists() and lock.read_text(encoding="utf-8") != data:
        raise ValueError("Existing stacking weights differ. Use a new output directory.")
    lock.write_text(data, encoding="utf-8")
    if args.freeze_only:
        return
    rows, cells = [], []
    for plan in plans:
        part, batteries = evaluate(args.run / plan["unit"], plan, protocol["seeds"])
        rows.extend(part)
        cells.extend(batteries)
    scores = pd.DataFrame(rows)
    scores.to_csv(args.output / "peng_cell_by_seed.csv", index=False)
    scores.groupby(["unit", "model"], sort=False)[["macro_rmse_pp", "macro_mape_pct"]].median().to_csv(
        args.output / "peng_cell_medians.csv")
    records = pd.concat(cells)
    paired_intervals(records).to_csv(args.output / "peng_paired_intervals.csv", index=False)
    summary = records.groupby(["unit", "cell", "model"])[["rmse_pp", "mape_pct"]].median().unstack("model")
    summary.columns = [f"{model.removeprefix('heldout_')}_{metric}" for metric, model in summary]
    summary.to_csv(args.output / "peng_battery_effect.csv")


if __name__ == "__main__":
    main()
