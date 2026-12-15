"""Test a two-state causal filter on the locked Peng refinement winners."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.constants import PROCESSED_RESULTS
from soh.metrics import summarize
from soh.peng import additive_gp, damage_filter
from soh.peng.charge_reference import components, reference
from soh.peng.data import read_cells, source_folds
from soh.peng.ensemble import layout
from soh.peng.evaluation import paired_risk
from soh.peng.protocol import locked
from soh.peng.run_data import load_groups


GRID = [dict(damage=d, gain=g, retention=r) for d,g,r in product((.05,.25),(.35,.7,.9),(.5,.9))]
ANCHOR_METHODS = ("holt", "bias", "temporal", additive_gp.NAME)


def check_anchor_plans(anchors):
    if len(anchors) != 11:
        raise ValueError(f"Expected refinement plans for all 11 Peng groups, found {len(anchors)}")
    unsupported = {group: plan["selected"] for group, plan in anchors.items()
                   if plan["selected"] not in ANCHOR_METHODS}
    if unsupported:
        raise ValueError(
            f"Cannot replay these refinement winners: {unsupported}. "
            f"The Peng damage-filter replay supports {', '.join(ANCHOR_METHODS)}. "
            "A physics refinement directory is supported when every selected anchor is one of these methods."
        )


def select(group, plan):
    frame = group.validation_frame(components(plan), additive_gp.predictions)
    splits = [(s,q,0,m) for (s,q),m in zip(source_folds(group.train),group.folds,strict=True)]
    base = reference(group, plan, frame, splits)
    rows, segments = layout(frame)
    ids, y = frame.index.get_level_values("cell"), frame.target.to_numpy()
    def errors(estimate):
        return summarize(ids.to_numpy(), y, estimate)[1][["rmse_pp", "mape_pct"]].to_numpy()
    prior = errors(base)
    chosen, risk = None, 0.
    for params in GRID:
        pred = damage_filter.apply(base, rows, segments, params)
        value = paired_risk(errors(pred), prior)
        if value < risk - 1e-10:
            chosen, risk = params, value
    return dict(params=chosen, risk=risk)


def cell_medians(records):
    """Collapse the paired test arms to one row per cell in the filtered groups."""
    data = pd.DataFrame.from_records(records, columns=["group", "cell", "seed", "method", "rows", "rmse_pp", "mape_pct"])
    keys = ["group", "cell"]
    result = data.groupby(keys).agg(scored_rows=("rows", "first"), seeds=("seed", "nunique"))
    for metric in ("rmse_pp", "mape_pct"):
        for arm in ("base", "selected"):
            result[f"{arm}_{metric}"] = data.loc[data.method == arm].groupby(keys)[metric].median()
        result[f"delta_{metric}"] = result[f"selected_{metric}"] - result[f"base_{metric}"]
    result["improved_both"] = (result.delta_rmse_pp < 0) & (result.delta_mape_pct < 0)
    return result


def run(root, out, run_dir=None, anchors_dir=None):
    prior_dir = anchors_dir or PROCESSED_RESULTS / "peng_online_refinement"
    anchors = json.loads((prior_dir/"plans.json").read_bytes())
    check_anchor_plans(anchors)
    out.mkdir(parents=True, exist_ok=True)
    locked(out/"protocol.json", dict(grid=GRID, baseline=f"{prior_dir.name}/selected", seeds=list(range(5))))
    plans = {g.name:select(g, anchors[g.name]) for g in load_groups(root, run_dir=run_dir)}
    if len(plans) != 11 or plans.keys() != anchors.keys():
        raise ValueError("Missing validation group")
    locked(out/"plans.json", plans)
    records = []
    cell_records = []
    for g in load_groups(root, run_dir=run_dir):
        plan = anchors[g.name]
        cells = read_cells(g.test_paths, g.roster, g.api)
        contexts = json.loads((g.reference/"contexts.json").read_bytes())
        for seed,frame,_ in g.test_frames(components(plan), additive_gp.predictions):
            base = reference(g, plan, frame, [(g.train,cells,seed,contexts[str(seed)])])
            rows, segments = layout(frame)
            params = plans[g.name]["params"]
            arms = {
                "base": base,
                "selected": damage_filter.apply(base, rows, segments, params),
                "free_level": damage_filter.apply(base, rows, segments, params, monotone=False),
                "gain_matched_ema": damage_filter.gain_matched_ema(base, rows, segments, params),
            }
            for name,p in arms.items():
                metrics, per_cell = summarize(frame.index.get_level_values("cell").to_numpy(), frame.target.to_numpy(), p)
                records.append(dict(group=g.name, seed=seed, method=name, **metrics))
                if params is not None and name in ("base", "selected"):
                    cell_records.extend(per_cell.assign(group=g.name, seed=seed, method=name).to_dict("records"))
    result = pd.DataFrame(records)
    key, measures = ["group","seed"], ["scored_rows","macro_rmse_pp","macro_mape_pct"]
    old = pd.read_csv(prior_dir/"by_seed.csv").query("method=='selected'").set_index(key)
    check = result.query("method=='base'").set_index(key, verify_integrity=True)
    if len(check) != 55 or set(check.index) != set(old.index):
        raise ValueError("Different Peng test roster")
    np.testing.assert_allclose(check[measures], old.loc[check.index,measures], rtol=0, atol=2e-6)
    cell_medians(cell_records).to_csv(out/"by_cell.csv", float_format="%.9f")
    result.to_csv(out/"controls_by_seed.csv",index=False)
    result = result[result.method.isin(("base", "selected"))]
    result.to_csv(out/"by_seed.csv",index=False)
    summary = result.groupby(["group","method"])[measures[1:]].median()
    summary.to_csv(out/"by_group.csv")
    print(summary.groupby("method").mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("artifacts","output"):
        parser.add_argument("--"+arg, required=True,type=Path)
    parser.add_argument("--run-dir", type=Path, help="Directory of a fresh full run containing peng, tabm and peng_neural.")
    parser.add_argument("--anchors", type=Path, help="Refinement output containing plans.json and by_seed.csv; "
                        f"supported winners: {', '.join(ANCHOR_METHODS)}.")
    args = parser.parse_args()
    with threadpool_limits(2):
        run(args.artifacts.resolve(), args.output, args.run_dir, args.anchors)
