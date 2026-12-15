"""Train compact models and select blends on the original Yohannes validation batteries."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.blend_selection import select_blend
from soh.constants import ARTIFACTS, DEFAULT_SEED, REPLAY_YOHANNES_COMMIT, YOHANNES_CHECKOUT
from soh.cycle_data import verify_commit
from soh.yohannes.chemistry_data import FOLDERS, PUBLISHED_WINDOW, build_split, load_reference
from soh.yohannes.chemistry_models import candidates, scores


def train(x, meta, mode, group):
    vx, tx = x["valid"], x["test"]
    valid = meta["valid"]
    yv = valid.target.to_numpy()
    tags = valid.cell.to_numpy()
    # The selector uses macro-cell errors, with equal emphasis on relative RMSE and MAPE.
    parts = list(valid.groupby("cell", sort=False).indices.values())
    def macro(p):
        result = [scores(yv[idx], p[idx]) for idx in parts]
        return np.mean([[r["rmse_pp"], r["mape_pct"]] for r in result], axis=0)
    trials, choices = [], {}
    for family, name, predict in candidates(x, meta):
        pred = predict(vx)
        statistic = macro(pred)
        if not trials:
            normalizer = statistic.clip(min=1e-10)
        cost = np.mean(statistic / normalizer)
        row = dict(dataset=group, mode=mode, family=family, config=name, validation_cost=cost,
                   **scores(yv, pred))
        trials.append(row)
        if family not in choices or cost < choices[family][0]:
            choices[family] = cost, name, pred, predict
    # Use the same reference scales as select_blend when picking its starting point.
    norm = macro(choices["ridge"][2]).clip(min=1e-10)
    best = min(choices, key=lambda name: np.mean(macro(choices[name][2]) / norm))
    weights, _ = select_blend({k: v[2][None, :] for k, v in choices.items()}, yv, tags, best)
    if len(weights) > 5 or not np.isclose(sum(weights.values()), 1):
        raise ValueError("Invalid blend")
    # All decisions are fixed. Evaluate the test predictions for each family finalist.
    predictions = {k: v[3](tx) for k, v in choices.items()}
    predictions["blend"] = sum(weights[k] * predictions[k] for k in weights)
    selected = {k: {"config": choices[k][1], "weight": float(w)} for k, w in weights.items()}
    rows = []
    for family, pred in predictions.items():
        if family == "blend":
            config = json.dumps(selected, sort_keys=True)
        else:
            config = choices[family][1]
        rows.append(dict(dataset=group, mode=mode, family=family, config=config,
                         best_single_on_valid=family == best, rows=len(pred), seed=DEFAULT_SEED,
                         **scores(meta["test"].target, pred)))
    return meta["test"].assign(prediction=predictions["blend"]), rows, trials


def one_dataset(group, author, loader, out, artifacts, after_charge_only=False, window=PUBLISHED_WINDOW):
    rows, trials, tests, references, splits = [], [], {}, [], {}
    for mode in (("after_charge",) if after_charge_only else ("online", "offline")):
        x, meta, split = build_split(author, group, mode, loader, window)
        splits[mode] = {k: {"cells": v, "rows": len(meta[k])} for k, v in split.items()}
        if mode == "offline":
            truth, archive, exact = load_reference(author, group, meta["test"], split)
        result, test_rows, validation = train(x, meta, mode, group)
        tests[mode] = result
        rows.extend(test_rows)
        trials.extend(validation)
        print(f"{group} {mode}: {test_rows[-1]['rmse_pp']:.4f} pp", flush=True)
    if after_charge_only:
        result.to_csv(artifacts / f"{group}_after_charge_predictions.csv.gz", index=False)
        pd.DataFrame(rows).to_csv(out / f"{group}_after_charge_models.csv", index=False)
        pd.DataFrame(trials).to_csv(out / f"{group}_after_charge_validation.csv", index=False)
        (out / f"{group}_after_charge_split.json").write_text(json.dumps(splits, indent=2), encoding="utf8")
        return
    for i, p in enumerate(archive, 1):
        references.append(dict(dataset=group, run=str(i), rows=len(truth), exact_rows=exact, **scores(truth, p)))
    mean = pd.DataFrame(references)[["rmse_pp", "mape_pct", "mae_pp"]].mean().to_dict()
    references.append(dict(dataset=group, run="mean_10_metrics", rows=len(truth), exact_rows=exact, **mean))
    author_mix = archive.mean(axis=0, dtype=np.float64)
    references.append(dict(dataset=group, run="uniform_10_predictions", rows=len(truth), exact_rows=exact,
                           **scores(truth, author_mix)))
    common = tests["online"].merge(tests["offline"], on=["cell", "cycle"], suffixes=("_online", "_offline"),
                                   validate="one_to_one")
    np.testing.assert_array_equal(common.target_online, common.target_offline)
    for mode in ("online", "offline"):
        key = f"prediction_{mode}"
        summary = scores(common.target_online, common[key])
        rows.append(dict(dataset=group, mode=mode + "_overlap", family="blend",
                         config="weights frozen in full run", best_single_on_valid=False, rows=len(common),
                         seed=DEFAULT_SEED, **summary))
    if exact:
        paired = tests["offline"].assign(author=author_mix)
        aligned = common.merge(paired[["cell", "cycle", "author"]], on=["cell", "cycle"], validate="one_to_one")
        references.append(dict(dataset=group, run="uniform_10_overlap", rows=len(aligned), exact_rows=True,
                               **scores(aligned.target_online, aligned.author)))
    for mode, table in tests.items():
        table.to_csv(artifacts / f"{group}_{mode}_predictions.csv.gz", index=False)
    for suffix, frame in (("models", rows), ("validation", trials), ("reference", references)):
        pd.DataFrame(frame).to_csv(out / f"{group}_{suffix}.csv", index=False)
    (out / f"{group}_split.json").write_text(json.dumps(splits, indent=2), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, default=YOHANNES_CHECKOUT)
    parser.add_argument("--datasets", nargs="+", choices=FOLDERS, default=list(FOLDERS))
    parser.add_argument("--after-charge-only", action="store_true",
                        help="Evaluate after a completed current charge, with no full-life filtering.")
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "yohannes_chemistry_refit/tables")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS / "yohannes_chemistry_refit/predictions")
    args = parser.parse_args()
    verify_commit(args.author, REPLAY_YOHANNES_COMMIT)
    spec = importlib.util.spec_from_file_location("yohannes_loader", args.author / "dataloader/dataloader.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    args.out.mkdir(parents=True, exist_ok=True)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for group in args.datasets:
            one_dataset(group, args.author, loader, args.out, args.artifacts, args.after_charge_only)


if __name__ == "__main__":
    main()
