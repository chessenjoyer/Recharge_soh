"""Compare an age spline with a boosted residual against the released Zhao online ensemble."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.age_residual import predict_age_residual
from soh.blend_selection import mix
from soh.constants import LIU_CHECKOUT, PGKAN_DATASETS, PROCESSED_RESULTS
from soh.cycle_data import online_cycles
from soh.matched_validation import restore_oof
from soh.metrics import pooled_scores, summarize
from soh.peng.evaluation import paired_intervals, paired_risk
from soh.peng.protocol import locked
from soh.pgkan_protocol import online_split
from soh.soh_models import pinned_kan


MODEL = "age_spline_boost"
SHARES = (0., .2, .5, 1.)
METRICS = ["rmse_pp", "mape_pct"]


def blend(weights, share):
    if share == 0:
        return weights.copy()
    if share == 1:
        return {MODEL: 1.}
    # The spline and booster occupy two of the five ensemble slots.
    keep = sorted(weights, key=weights.get, reverse=True)[:3]
    mass = sum(weights[name] for name in keep)
    return {MODEL: share, **{name: (1-share)*weights[name]/mass for name in keep}}


def cell_errors(frame, forecast):
    return summarize(frame.cell.to_numpy(), frame.target.to_numpy(), forecast)[1]


def select(root, out):
    choices, rows = {}, []
    source = root / LIU_CHECKOUT
    kan = pinned_kan(source)
    control = pd.read_csv(PROCESSED_RESULTS / "selections/protocol_validation.csv").query(
        "protocol == 'Zhao PGKAN · online'").set_index("group")
    for group in PGKAN_DATASETS:
        names, _, nominal, selection = online_split(root, group)
        folder = root / "soh_pgkan_neural_blends_dec01" / group
        recipe = json.loads((folder / "blend.json").read_bytes())
        data = online_cycles(names, source, nominal)
        frame, check = restore_oof(data, selection, folder, recipe, kan)
        np.testing.assert_allclose(check, control.loc[group, ["our_val_rmse","our_val_mape"]].astype(float),
                                   atol=2e-6, rtol=0)
        x, y, cells, _ = data
        for fold in selection["validation_folds"]:
            fit, valid = (np.isin(cells, fold[k]) for k in ("train_cells", "validation_cells"))
            if not (fit ^ valid).all():
                raise ValueError(f"Invalid outer fold: {group}")
            frame.loc[valid, MODEL] = predict_age_residual(x[fit], y[fit], cells[fit], x[valid])
        frame = frame[np.isfinite(y) & (y > 0)]
        incumbent = recipe["weights"]
        baseline = cell_errors(frame, mix(frame, incumbent))[METRICS].to_numpy()
        choice, best = 0., 0.
        for share in SHARES:
            forecast = mix(frame, blend(incumbent, share))
            pooled = np.asarray(pooled_scores(frame.target, forecast))
            risk = paired_risk(cell_errors(frame, forecast)[METRICS].to_numpy(), baseline)
            rows.append(dict(group=group, share=share, risk=risk, rmse_pp=pooled[0],
                             mape_pct=pooled[1], rows=len(frame), cells=frame.cell.nunique()))
            if risk < best - 1e-10 and (pooled <= check).all():
                best, choice = risk, share
        choices[group] = dict(share=choice, weights=blend(incumbent, choice))
        print(f"Validation {group}: share={choice}", flush=True)
    locked(out / "plans.json", choices)
    pd.DataFrame(rows).to_csv(out / "validation.csv", index=False)


def score(root, out):
    plans = json.loads((out / "plans.json").read_bytes())
    if set(plans) != set(PGKAN_DATASETS):
        raise ValueError("Lock all validation decisions before opening test forecasts")
    source = root / LIU_CHECKOUT
    release = pd.read_csv(PROCESSED_RESULTS / "online_neural_blends/comparisons.csv").query(
        "protocol == 'Zhao PGKAN · online'").set_index("group")
    cells_out, groups = [], []
    validation = pd.read_csv(out / "validation.csv").set_index(["group", "share"])
    for group in PGKAN_DATASETS:
        train, test, nominal, _ = online_split(root, group)
        x, y, ids, _ = online_cycles(train, source, nominal)
        q, truth, qids, cycles = online_cycles(test, source, nominal)
        estimates = pd.DataFrame({"cell": qids, "cycle": cycles, "raw_target": truth,
                                  MODEL: predict_age_residual(x, y, ids, q)})
        folder = root / "soh_pgkan_neural_blends_dec01" / group
        saved = pd.read_csv(folder / "predictions.csv.gz")
        frame = saved.merge(estimates, on=["cell", "cycle"], validate="one_to_one", how="left")
        if len(frame) != release.loc[group, "rows"] or frame[MODEL].isna().any():
            raise ValueError(f"Missing test pairs: {group}")
        np.testing.assert_allclose(frame.target_author, frame.raw_target, atol=2.5e-7, rtol=0)
        frame["target"] = frame.target_author
        plan = plans[group]
        frozen = frame.selected.to_numpy()
        selected = mix(frame, plan["weights"])
        if plan["share"] == 0:
            selected = frozen
        elif plan["share"] < 1:
            # Use the archived prediction itself when the full incumbent fits the budget.
            weights = json.loads((folder / "blend.json").read_bytes())["weights"]
            if len(weights) <= 3:
                np.testing.assert_allclose(mix(frame, weights), frozen, rtol=0, atol=2e-6)
                selected = (1-plan["share"])*frozen + plan["share"]*frame[MODEL].to_numpy()
        summary = dict(group=group, share=plan["share"], test_rows=len(frame), test_cells=frame.cell.nunique())
        for label, forecast, share in (("current", frozen, 0.),
                                       ("candidate", frame[MODEL].to_numpy(), 1.),
                                       ("selected", selected, plan["share"])):
            by_cell = cell_errors(frame, forecast)
            cells_out.append(by_cell.assign(group=group, method=label))
            for k in METRICS:
                summary[f"val_{label}_{k}"] = validation.loc[(group, share), k]
                summary[f"test_{label}_{k}"] = by_cell[k].mean()
        np.testing.assert_allclose([summary["test_current_rmse_pp"], summary["test_current_mape_pct"]],
                                   release.loc[group, ["our_rmse", "our_mape"]].astype(float), atol=2e-6, rtol=0)
        groups.append(summary)
        print(f"Test {group}", flush=True)
    pd.DataFrame(groups).to_csv(out / "comparison.csv", index=False)
    cells = pd.concat(cells_out, ignore_index=True)
    cells.to_csv(out / "test_cells.csv", index=False)
    pairs = cells.rename(columns={"group": "unit", "method": "model"}).assign(seed=42)
    results = [("all", pairs), *pairs.groupby("unit", sort=False)]
    intervals = [paired_intervals(part, models=("selected",), reference="current").assign(group=label)
                 for label, part in results]
    pd.concat(intervals, ignore_index=True).to_csv(out / "paired_intervals.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "pgkan_age_residual")
    p.add_argument("--stage", choices=("all", "select", "score"), default="all")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.stage in ("select", "all"):
            select(args.artifacts.resolve(), args.output)
        if args.stage in ("score", "all"):
            score(args.artifacts.resolve(), args.output)
