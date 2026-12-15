"""Audit two Peng groups with nested CNN epoch selection and a conservative blend."""
import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from benchmarks.peng_cnn_blend import add_cnn, choose
from soh.blend_selection import mix
from soh.metrics import pool_error_summaries, pooled_scores, summarize
from soh.peng.charge_reference import CurrentEnsemble, postprocess
from soh.peng.ensemble import component_count
from soh.peng.protocol import locked
from soh.peng.run_data import load_groups
from soh.peng.stable_charge_blend import METRICS, select_stable


GROUPS = ("XJTU-3C", "XJTU-satellite")


def check_epoch_protocol(models):
    for group in GROUPS:
        protocol = json.loads((models / group / "protocol.json").read_bytes())
        if (protocol.get("group") != group or protocol.get("outer_epoch_selection") !=
                "median of three inner battery folds, outer labelled context only"):
            raise ValueError(f"{group} requires CNN forecasts trained with --nested-epochs")


def fixed(f, weights, processing):
    return postprocess(mix(f, weights), f, processing)


def evaluate(frame, old, plans):
    forecasts = {"current": old, "single": frame[plans["single"]].to_numpy()}
    previous = plans["original_algorithm_nested"]
    forecasts["original_algorithm_nested"] = fixed(frame, previous["weights"], previous["postprocessing"])
    stable = plans["stable"]
    for label, key in [("before_gate", "before_gate"), ("stable", "weights")]:
        forecasts[label] = fixed(frame, stable[key], stable["postprocessing"])
    ids = frame.index.get_level_values("cell").to_numpy()
    return pd.concat([summarize(ids, frame.target.to_numpy(), p)[1].assign(method=name)
                      for name, p in forecasts.items()], ignore_index=True)


def select(args, baseline):
    plans, heldout, validation = {}, [], []
    for g in load_groups(args.artifacts, GROUPS):
        frame, old, incumbent = baseline.validation(g)
        paths = [args.forecasts/g.name/f"fold_{k}.npz" for k in range(len(g.folds))]
        frame = add_cnn(frame, paths, [f["valid"] for f in g.folds])
        def rank_single(name):
            return *pooled_scores(frame.target, frame[name]), name
        single = min((k for k in frame if k != "target" and component_count([k]) == 1), key=rank_single)
        standard = choose(frame, old, incumbent)[0]["selected"]
        stable, diagnostics = select_stable(frame, incumbent, g.folds)
        plans[g.name] = dict(stable=stable, original_algorithm_nested=standard, single=single)
        heldout.extend(dict(group=g.name, **d) for d in diagnostics)
        validation.append(evaluate(frame, old, plans[g.name]).assign(group=g.name))
    locked(args.output/"stable_plans.json", plans)
    pd.DataFrame(heldout).to_csv(args.output/"heldout_folds.csv", index=False)
    detail = pd.concat(validation, ignore_index=True)
    detail.to_csv(args.output/"nested_validation_cells.csv", index=False)
    pooled = detail.groupby(["group", "method"])[["rows", *METRICS]].apply(pool_error_summaries)
    pooled.astype({"rows": int}).to_csv(args.output/"nested_validation_groups.csv")


def score(args, baseline):
    plans = json.loads((args.output/"stable_plans.json").read_bytes())
    if set(plans) != set(GROUPS):
        raise ValueError("Both validation plans must be frozen before scoring")
    results = []
    for g in load_groups(args.artifacts, GROUPS):
        for seed, frame, old in baseline.test(g):
            frame = add_cnn(frame, [args.forecasts/g.name/f"test_{seed}.npz"], [g.roster["per_cell"]])
            results.append(evaluate(frame, old, plans[g.name]).assign(group=g.name, seed=seed))
    cells = pd.concat(results, ignore_index=True)
    per_seed = cells.groupby(["group", "method", "seed"])[METRICS].mean()
    if len(per_seed) != len(GROUPS)*5*5:
        raise ValueError("Incomplete paired test results")
    cells.to_csv(args.output/"nested_test_cells.csv", index=False)
    per_seed.groupby(["group", "method"]).median().to_csv(args.output/"nested_test_groups.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("artifacts","forecasts","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--stage", choices=("select","score"), required=True)
    parser.add_argument("--models", type=Path, help="CNN protocol directory (defaults to models next to curves)")
    args = parser.parse_args()
    args.artifacts = args.artifacts.resolve()
    check_epoch_protocol(args.models or args.forecasts.parent / "models")
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        (select if args.stage == "select" else score)(args, CurrentEnsemble())
