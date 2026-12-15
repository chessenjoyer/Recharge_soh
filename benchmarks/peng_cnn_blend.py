"""Fit Peng ensemble weights on validation batteries, then score the frozen plans."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.blend_selection import mix
from soh.constants import MAX_ENSEMBLE_MODELS, PROCESSED_RESULTS
from soh.metrics import pooled_scores, summarize
# Re-export CNN helpers for compatibility.
from soh.peng.charge_blend import select_weights
from soh.peng.charge_reference import CurrentEnsemble, postprocess, reference
from soh.peng.cnn_forecasts import CNN, add_cnn, validation_frames
from soh.peng.cnn_selection import METRICS, choose
from soh.peng.data import author_api, source_folds
from soh.peng.ensemble import component_count
from soh.peng.evaluation import paired_risk
from soh.peng.history import KEY, align
from soh.peng.protocol import locked
from soh.peng.run_data import load_groups, row_index


def pooled_validation(group, frame, old, baseline, plans):
    anchor = baseline.anchors[group.name]
    if anchor["selected"] == "bias":
        splits = [(src, val, 0, manifest) for (src, val), manifest
                  in zip(source_folds(group.train), group.folds, strict=True)]
        archived = reference(group, anchor, frame, splits)
        old = postprocess(archived, frame, {"damage_filter": baseline.filters[group.name]["params"]})
    cells = frame.index.get_level_values("cell")
    expected = row_index(group.train)
    if (frame.index.has_duplicates or len(frame) != len(expected) or not frame.index.isin(expected).all()
            or set(cells) != {c for fold in group.folds for c in fold["valid"]}):
        raise ValueError(f"{group.name}: incomplete or repeated validation rows")
    row = dict(group=group.name, validation_rows=len(frame), validation_cells=cells.nunique())
    estimates = {"current": old}
    for method, plan in plans.items():
        estimates[method] = postprocess(mix(frame, plan["weights"]), frame, plan["postprocessing"])
    for method, forecast in estimates.items():
        row[f"{method}_val_rmse"], row[f"{method}_val_mape"] = pooled_scores(frame.target, forecast)
    return row


def select_all(artifacts, forecasts, out, baseline):
    plans, audit, pooled = {}, [], []
    for group, frame, old, recipe in validation_frames(artifacts, forecasts, baseline):
        plans[group.name], candidates = choose(frame, old, recipe)
        audit.extend(dict(group=group.name, **c) for c in candidates)
        pooled.append(pooled_validation(group, frame, old, baseline, plans[group.name]))
        print(f"Validation complete: {group.name}", flush=True)
    if len(plans) != 11:
        raise ValueError("Expected 11 validation groups")
    locked(out / "plans.json", plans)
    pd.DataFrame(audit).to_csv(out / "validation.csv", index=False)
    pd.DataFrame(pooled).to_csv(out / "by_group_validation.csv", index=False)


def score_all(artifacts, forecasts, out, baseline):
    plans = json.loads((out / "plans.json").read_bytes())
    previous = pd.read_csv(PROCESSED_RESULTS / "peng_damage_filter/by_seed.csv").query("method == 'selected'")
    previous = previous.set_index(["group", "seed"], verify_integrity=True)
    cells = []
    for group in load_groups(artifacts):
        for seed, frame, old in baseline.test(group, historical_comparison=True):
            path = forecasts / group.name / f"test_{seed}.npz"
            frame = add_cnn(frame, [path], [group.roster["per_cell"]])
            predictions = {"current": old}
            for method, plan in plans[group.name].items():
                if component_count(plan["weights"]) != plan["model_count"] or plan["model_count"] > MAX_ENSEMBLE_MODELS:
                    raise ValueError(f"Invalid model budget in {group.name}")
                if "age_reference" in plan["weights"]:
                    raise ValueError("This plan uses the removed age_reference. Rerun selection.")
                predictions[method] = postprocess(mix(frame, plan["weights"]), frame, plan["postprocessing"])
            for method, p in predictions.items():
                scores, detail = summarize(frame.index.get_level_values("cell").to_numpy(), frame.target.to_numpy(), p)
                if method == "current":
                    columns = ["scored_rows", "macro_rmse_pp", "macro_mape_pct"]
                    np.testing.assert_allclose([scores[c] for c in columns],
                                               previous.loc[(group.name, seed), columns].to_numpy(dtype=float),
                                               rtol=0, atol=2e-6)
                cells.append(detail.assign(group=group.name, seed=seed, method=method))
        print(f"Test complete: {group.name}", flush=True)
    per_cell = pd.concat(cells, ignore_index=True)
    per_seed = per_cell.groupby(["group", "seed", "method"])[METRICS].mean()
    if len(per_seed) != 11 * 5 * 3:
        raise ValueError("Missing or repeated test group, seed or method")
    per_cell.to_csv(out / "by_cell.csv", index=False)
    per_seed.to_csv(out / "by_seed.csv")
    scores = per_seed.groupby(["group", "method"]).median().unstack("method")
    scores.columns = [f"{method}_{metric}" for metric, method in scores.columns]
    paper = pd.read_csv(PROCESSED_RESULTS / "full_suite/peng_article_refit.csv").set_index("unit")
    paper = paper[["paper_model", "refit_rmse_pp", "refit_mape_pct"]].rename(
        columns={"refit_rmse_pp": "peng_rmse_pp", "refit_mape_pct": "peng_mape_pct"})
    paper.join(scores, validate="one_to_one").rename_axis("group").to_csv(out / "by_group.csv")


def train_cnn(artifacts, forecasts, output, device, stage):
    subprocess.run([
        sys.executable, "-m", "benchmarks.peng_charge_articles", "--attention-only", "--all-groups",
        "--sources", str(artifacts / "article_sources"), "--reference", str(artifacts / "soh_peng_full_20261201"),
        "--output", str(output / "cnn_metrics"), "--predictions", str(forecasts), "--device", device,
        "--stage", stage,
    ], check=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True, help="ReCharge data and base predictions.")
    parser.add_argument("--output", type=Path, help="Results directory (default: ARTIFACTS/peng_cnn_blend).")
    parser.add_argument("--forecasts", type=Path, help="Per-cycle CNN forecasts (default: OUTPUT/curves).")
    parser.add_argument("--train-cnn", action="store_true",
                        help="Train both CNNs for each stage. Test training requires saved validation weights.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                        help="Device for CNN training (default: CUDA if available, otherwise CPU).")
    parser.add_argument("--stage", choices=("all", "select", "score", "validation-metrics"), default="all")
    return parser.parse_args(argv)


def run(args):
    artifacts = args.artifacts.resolve()
    output = args.output or artifacts / "peng_cnn_blend"
    forecasts = args.forecasts or output / "curves"
    output.mkdir(parents=True, exist_ok=True)
    current = CurrentEnsemble()
    with threadpool_limits(limits=2):
        if args.stage == "validation-metrics":
            plans = json.loads((output / "plans.json").read_bytes())
            pooled = [pooled_validation(group, frame, old, current, plans[group.name])
                      for group, frame, old, _ in validation_frames(artifacts, forecasts, current)]
            if len(pooled) != 11 or {row["group"] for row in pooled} != set(plans):
                raise ValueError("Expected one pooled validation result per frozen group")
            pd.DataFrame(pooled).to_csv(output / "by_group_validation.csv", index=False)
        if args.stage in ("select", "all"):
            if args.train_cnn:
                train_cnn(artifacts, forecasts, output, args.device, "validation")
            select_all(artifacts, forecasts, output, current)
        if args.stage in ("score", "all"):
            if args.train_cnn:
                plans = json.loads((output / "plans.json").read_bytes())
                api = author_api(artifacts / "article_sources/peng_srl_soh")
                complete = all(set(plans.get(name, {})) == {"selected", "without_cnn"}
                               for name, _, _ in api.data.FIT_UNITS)
                if not complete or len(plans) != len(api.data.FIT_UNITS):
                    raise ValueError("Select ensemble weights for every Peng group before the test stage")
                train_cnn(artifacts, forecasts, output, args.device, "test")
            score_all(artifacts, forecasts, output, current)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
