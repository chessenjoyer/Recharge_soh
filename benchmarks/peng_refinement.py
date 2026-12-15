"""Select one online refinement per Peng group, then score five locked refits."""
import argparse
import json
from pathlib import Path
from functools import partial

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.blend_selection import mix
from soh.constants import PROCESSED_RESULTS
from soh.metrics import summarize
from soh.peng import additive_gp, bias, exposure, pohlmann_gp, transfer
from soh.peng.data import read_cells
from soh.peng.ensemble import layout, select_share, trend, update_weights
from soh.peng.evaluation import paired_risk
from soh.peng.history import lag_corrected_level, track_model_changes
from soh.peng.protocol import locked
from soh.peng.run_data import load_groups


REGRESSORS = (transfer, pohlmann_gp, additive_gp)


def forecasts(source, query, api, seed, manifest, nominal, names, *, models, audit):
    result = {}
    for model in models:
        kwargs = {"audit": audit} if model.NAME == "neural_exposure" else {}
        result.update(model.predictions(source, query, api, seed, manifest, nominal, names, **kwargs))
    return result


def temporal_plan(frame, base):
    rows, segments = layout(frame)
    cells = frame.index.get_level_values("cell").to_numpy()
    y = frame.target.to_numpy()
    p = trend(mix(frame, base["weights"]), rows, segments, base["span"])
    def errors(span, down):
        prediction = lag_corrected_level(p, rows, segments, span, down)
        return summarize(cells, y, prediction)[1][["rmse_pp", "mape_pct"]].to_numpy()
    reference = errors(1, False)
    best = dict(span=1, downward_only=False, risk=0.)
    for span in (4, 12, 32, 96):
        for down in (False, True):
            risk = paired_risk(errors(span, down), reference)
            if risk < best["risk"] - 1e-10:
                best = dict(span=span, downward_only=down, risk=risk)
    return best


def observer_forecast(frame, plan):
    rows, segments = layout(frame)
    anchor = trend(mix(frame, plan["anchor_weights"]), rows, segments, plan["span"])
    return track_model_changes(anchor, frame[plan["model"]].to_numpy(), rows, segments, plan["correction_span"])


def select_observer(frame, base, models):
    ids = frame.index.get_level_values("cell").to_numpy()
    rows, segments = layout(frame)
    target = frame.target.to_numpy()
    def errors(values):
        return summarize(ids, target, values)[1][["rmse_pp", "mape_pct"]].to_numpy()
    reference = errors(trend(mix(frame, base["weights"]), rows, segments, base["span"]))
    options = []
    for model in models:
        # Reserve one slot for the physical model; preserve the relative anchor weights.
        joint = update_weights(base["weights"], model.NAME, .5)
        anchor = {k: 2*w for k,w in joint.items() if k != model.NAME}
        for span in (3, 8, 24):
            plan = dict(model=model.NAME, anchor_weights=anchor, span=base["span"], correction_span=span)
            plan["risk"] = paired_risk(errors(observer_forecast(frame, plan)), reference)
            options.append(plan)
    return min(options, key=lambda p:p["risk"])


def select(group, base, models, physical, audit):
    calibration, cells = bias.validate(group, base)
    names = set(base["weights"]) | {model.NAME for model in models}
    frame = group.validation_frame(names, partial(forecasts, models=models, audit=audit))
    temporal = temporal_plan(frame, base)
    plans = {"bias": calibration, "temporal": temporal}
    for model in models:
        plans[model.NAME] = select_share(frame, base, model.NAME)
    if physical:
        plans["observer"] = select_observer(frame, base, physical)
    risks = {"holt": 0., **{name: p["risk"] for name,p in plans.items()}}
    return dict(base=base, **plans, selected=min(risks, key=risks.get)), cells


def score_group(group, plan, models, physical, audit):
    base = plan["base"]
    query = read_cells(group.test_paths, group.roster, group.api)
    contexts = json.loads((group.reference/"contexts.json").read_bytes())
    names = set(base["weights"]) | {model.NAME for model in models}
    if physical:
        names.update(exposure.ABLATIONS)
    records = []
    for seed, frame, _ in group.test_frames(names, partial(forecasts, models=models, audit=audit)):
        rows, segments = layout(frame)
        def holt(weights):
            return trend(mix(frame, weights), rows, segments, base["span"])
        baseline = holt(base["weights"])
        temporal = plan["temporal"]
        pred = dict(holt=baseline,
                    temporal=lag_corrected_level(baseline, rows, segments, temporal["span"], temporal["downward_only"]),
                    bias=bias.forecast(group.train, query, group, seed, contexts[str(seed)],
                                       frame.drop(columns="target"), base, plan["bias"]))
        for model in models:
            pred[model.NAME] = holt(plan[model.NAME]["weights"])
            pred[model.NAME+"_alone"] = frame[model.NAME].to_numpy()
        if physical:
            pred["observer"] = observer_forecast(frame, plan["observer"])
            for name in exposure.ABLATIONS:
                pred[name] = frame[name].to_numpy()
        pred["selected"] = pred[plan["selected"]]
        for method, values in pred.items():
            scores, _ = summarize(frame.index.get_level_values("cell").to_numpy(), frame.target.to_numpy(), values)
            records.append(dict(group=group.name, seed=seed, method=method, **scores))
    return records


def run(artifacts, output, physical=(), run_dir=None):
    models = REGRESSORS + physical
    prior = PROCESSED_RESULTS/"peng_causal_stack"
    anchors = json.loads((prior/"weights.json").read_bytes())
    output.mkdir(parents=True, exist_ok=True)
    plans, diagnostics, epochs = {}, [], []
    for group in load_groups(artifacts, run_dir=run_dir):
        audit = []
        plans[group.name], cells = select(group, anchors[group.name]["filter"], models, physical, audit)
        epochs.extend(dict(group=group.name, stage=f"fold{i}", **row) for i,row in enumerate(audit))
        diagnostics.append(cells)
        print("Validation", group.name, plans[group.name]["selected"], flush=True)
    if len(plans) != 11 or plans.keys() != anchors.keys():
        raise ValueError("Incomplete Peng validation roster")
    locked(output/"plans.json", plans)
    pd.concat(diagnostics).to_csv(output/"validation_cells.csv", index=False)
    records = []
    for group in load_groups(artifacts, run_dir=run_dir):
        audit = []
        records.extend(score_group(group, plans[group.name], models, physical, audit))
        epochs.extend(dict(group=group.name, stage=f"seed{row['seed']}", **row) for row in audit)
        print("Test", group.name, flush=True)
    scores = pd.DataFrame(records)
    keys, metrics = ["group","seed"], ["macro_rmse_pp","macro_mape_pct"]
    old = pd.read_csv(prior/"by_seed.csv").query("arm == 'filter'").set_index(keys)
    current = scores.query("method == 'holt'").set_index(keys)
    methods = ["holt","bias","temporal","selected", *[m.NAME for m in models], *[m.NAME+"_alone" for m in models]]
    if physical:
        methods.extend(["observer", *exposure.ABLATIONS])
    if len(scores) != len(old)*len(methods) or scores.duplicated(keys+["method"]).any() or set(old.index) != set(current.index):
        raise ValueError("Unaligned evaluation")
    np.testing.assert_allclose(current[metrics], old.loc[current.index, metrics], atol=2e-6, rtol=0)
    scores.to_csv(output/"by_seed.csv", index=False)
    if physical:
        if len(epochs) != 88:
            raise ValueError("Missing neural exposure training records")
        pd.DataFrame(epochs).to_csv(output/"neural_epochs.csv", index=False)
    table = scores.groupby(["group","method"])[metrics].median().unstack()
    comparison = pd.read_csv(prior/"comparison.csv").set_index("group")[["author_rmse","author_mape","filter_rmse","filter_mape"]]
    for method in methods[1:]:
        comparison[[method+"_rmse",method+"_mape"]] = table.xs(method, level="method", axis=1).loc[comparison.index,metrics]
    comparison["choice"] = [plans[name]["selected"] for name in comparison.index]
    comparison.to_csv(output/"comparison.csv")
    print(comparison.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path, help="full_run directory containing peng/, tabm/ and peng_neural/.")
    parser.add_argument("--physics", action="store_true", help="Also fit irreversible-exposure models and test their ablations.")
    args = parser.parse_args()
    physical = ()
    if args.physics:
        from soh.peng import neural_exposure, physical_gp
        physical = (exposure, neural_exposure, physical_gp)
    with threadpool_limits(2):
        run(args.artifacts.resolve(), args.output, physical, args.run_dir)
