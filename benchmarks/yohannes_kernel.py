"""Fit charge kernels on eight cell-disjoint splits; freeze choices before test scoring."""

import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from soh.constants import PROCESSED_RESULTS
from soh.metrics import pooled_scores
from soh.yohannes.chemistry_data import FOLDERS, build_split
from soh.yohannes.kernel_health import KernelSettings, predict_split
from soh.yohannes.online_protocol import (MODES, load_author, read_plans, test_baseline, test_baselines,
                                         train_digest, validation_baselines, validation_reference)


SETTINGS = [KernelSettings(trend, length) for trend in (False, True) for length in (0.5, 1.0)]


def select(artifacts, output):
    author, loader = load_author(artifacts)
    validation = validation_baselines(PROCESSED_RESULTS)
    plans, candidates = [], []
    for group in FOLDERS:
        for mode, protocol in MODES.items():
            x, meta, _ = build_split(author, group, mode, loader, parts=("train", "valid"))
            valid = meta["valid"]
            ref = validation_reference(validation, artifacts, valid, group, mode)
            options = []
            for settings in SETTINGS:
                rmse, mape = pooled_scores(valid.target, predict_split(settings, x, meta, "valid"))
                options.append(dict(group=group, mode=mode, **vars(settings), val_rmse=rmse, val_mape=mape))
            candidates.extend(options)
            eligible = [r for r in options if r["val_rmse"] < ref.our_val_rmse and r["val_mape"] < ref.our_val_mape]
            best = min(eligible or options, key=lambda r: r["val_rmse"] / ref.our_val_rmse + r["val_mape"] / ref.our_val_mape)
            plans.append({**best, "use_kernel": bool(eligible), "base_val_rmse": ref.our_val_rmse,
                          "base_val_mape": ref.our_val_mape, "validation_rows": len(valid),
                          "train_sha256": train_digest(x["train"], meta["train"])})
    pd.DataFrame(candidates).to_csv(output / "validation.csv", index=False)
    (output / "plan.json").write_text(json.dumps(plans, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def score(artifacts, output):
    plans = read_plans(output / "plan.json")
    release = test_baselines(PROCESSED_RESULTS)
    author, loader = load_author(artifacts)
    results = []
    for plan in plans:
        group, mode = plan["group"], plan["mode"]
        x, meta, _ = build_split(author, group, mode, loader, parts=("train", "test"))
        if train_digest(x["train"], meta["train"]) != plan["train_sha256"]:
            raise ValueError(f"{group}/{mode}: training data changed after selection")
        test = meta["test"]
        base = test_baseline(release, artifacts, test, group, mode)
        settings = KernelSettings(plan["trend"], plan["length_scale"])
        kernel = pooled_scores(test.target, predict_split(settings, x, meta, "test"))
        selected = kernel if plan["use_kernel"] else base
        results.append({**{k: v for k, v in plan.items() if k != "train_sha256"},
                        "test_cells": test.cell.nunique(), "test_rows": len(test),
                        "base_rmse": base[0], "base_mape": base[1], "kernel_rmse": kernel[0], "kernel_mape": kernel[1],
                        "selected_rmse": selected[0], "selected_mape": selected[1]})
    pd.DataFrame(results).to_csv(output / "comparison.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("select", "score", "all"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if args.stage in ("select", "all"):
            select(args.artifacts, args.output)
        if args.stage in ("score", "all"):
            score(args.artifacts, args.output)


if __name__ == "__main__":
    main()
