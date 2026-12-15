"""Battery-paired validation of bounded blend updates and causal trend filtering."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.blend_selection import mix
from soh.metrics import summarize
from soh.peng.challengers import new_predictions
from soh.peng.data import read_cells, source_folds
from soh.peng.evaluation import paired_risk
from soh.peng.ensemble import SHARES, layout, trend, update_weights
from soh.peng.protocol import locked
from soh.peng.liu_models import NAMES
from soh.peng.run_data import load_groups, row_index
from soh.peng import trajectory


EXTRA = ("gbdt_raw", "gbdt_history", "gbdt_srl", "tabpfn_raw", "tabpfn_history")
SPANS = (1, 3, 8, 20, 48)


def load_cache(folder, cells, models):
    idx = row_index(cells)
    manifest = json.loads((folder/"context.json").read_bytes())
    if manifest["query"] != [c.cell_id for c in cells] or manifest["query_rows"] != len(idx):
        raise ValueError(f"Battery roster mismatch: {folder}")
    return pd.DataFrame({k: np.load(folder/(k+".npy"), allow_pickle=False) for k in models}, index=idx)


def choose(frame, incumbent, extra):
    y = frame.target.to_numpy()
    rows, seg = layout(frame)
    starts = [s.start for s in seg]
    lengths = np.array([s.stop-s.start for s in seg])

    def losses(pred):
        err = pred-y
        rmse = np.sqrt(np.add.reduceat(err**2, starts)/lengths)
        mape = np.add.reduceat(np.abs(err)/y, starts)/lengths
        return np.column_stack((rmse, mape))

    base = losses(mix(frame, incumbent))
    def risk(pred):
        return paired_risk(losses(pred), base)

    def plan(w, span, score):
        return dict(weights=w, span=span, paired_risk=score)

    raw = plan(incumbent, 1, 0.)
    blended = raw
    for name in (*NAMES, *extra):
        for share in SHARES:
            weights = update_weights(incumbent, name, share)
            value = risk(mix(frame, weights))
            if value < blended["paired_risk"] - 1e-10:
                blended = plan(weights, 1, value)

    def smooth(start):
        best = start
        pred = mix(frame, start["weights"])
        for span in SPANS[1:]:
            value = risk(trend(pred, rows, seg, span))
            if value < best["paired_risk"] - 1e-10:
                best = plan(start["weights"], span, value)
        return best

    filtered, combined = smooth(raw), smooth(blended)
    primary = min((raw, filtered, blended, combined), key=lambda p: p["paired_risk"])
    return dict(current=raw, blend=blended, filter=filtered, primary=primary)


def predict_components(source, query, api, seed, context, nominal, names):
    args = source, query, api, seed, context, nominal, names
    return {**new_predictions(*args), **trajectory.predictions(*args)}


def validation_plan(group, folder, extra):
    """Align predictions on held-out development cells before choosing the ensemble."""
    incumbent = group.original["weights"]
    frame = group.validation_frame(set(incumbent) | set(extra), predict_components)
    folds = [
        load_cache(folder / f"fold{i}", valid, NAMES)
        for i, (_, valid) in enumerate(source_folds(group.train))
    ]
    frame = frame.join(pd.concat(folds, verify_integrity=True), validate="one_to_one")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Missing out-of-fold predictions in {group.name}")
    return choose(frame, incumbent, extra)


def test_scores(group, folder, plans):
    """Score validation-locked ensembles on the same cells for all five refits."""
    needed = set().union(*(plan["weights"] for plan in plans.values()))
    liu_names = sorted(needed.intersection(NAMES))
    cells = read_cells(group.test_paths, group.roster, group.api)
    records = []
    for seed, frame, baseline in group.test_frames(needed.difference(liu_names), predict_components):
        frame = frame.join(load_cache(folder / f"seed{seed}", cells, liu_names), validate="one_to_one")
        rows, segments = layout(frame)
        ids = frame.index.get_level_values("cell").to_numpy()
        target = frame.target.to_numpy()
        np.testing.assert_allclose(mix(frame, plans["current"]["weights"]), baseline, atol=3e-7, rtol=0)
        for arm, plan in plans.items():
            prediction = trend(mix(frame, plan["weights"]), rows, segments, plan["span"])
            metrics, _ = summarize(ids, target, prediction)
            records.append(dict(group=group.name, seed=seed, arm=arm, **metrics))
    return records


def run(root, out, include_trajectory):
    cache = root/"liu_peng_online_200epochs_es20"
    out.mkdir(parents=True, exist_ok=True)
    plans = {}
    extra = (*EXTRA, *trajectory.TRAJECTORY) if include_trajectory else EXTRA
    locked(out/"protocol.json", dict(extra=extra, shares=SHARES, spans=SPANS, seeds=list(range(5)),
           primary="minimum worst paired one-standard-error bound on relative RMSE and MAPE"))
    for group in load_groups(root):
        plans[group.name] = validation_plan(group, cache / group.name, extra)
        print("Validation", group.name, plans[group.name]["primary"], flush=True)
    if len(plans) != 11:
        raise ValueError("Incomplete validation")
    locked(out/"weights.json", plans)
    records = []
    for group in load_groups(root):
        records.extend(test_scores(group, cache / group.name, plans[group.name]))
        print("Test", group.name, flush=True)
    scores = pd.DataFrame(records)
    scores.to_csv(out/"by_seed.csv", index=False)
    table = scores.groupby(["group","arm"])[["macro_rmse_pp","macro_mape_pct"]].median()
    table.to_csv(out/"by_group.csv")
    print(table.groupby("arm").mean().to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("artifacts", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--trajectory", action="store_true", help="Include multiscale ridge and its radial correction.")
    args = parser.parse_args()
    with threadpool_limits(2):
        run(args.artifacts.resolve(), args.output, args.trajectory)
