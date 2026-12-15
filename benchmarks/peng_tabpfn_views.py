"""Evaluate a fixed, equal-weight blend of the three Peng TabPFN inputs."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from soh.peng.data import (
    FEATURE_VIEWS,
    WANG_DATA_COMMIT,
    article_archive,
    author_api,
    build_features,
    cell_rows,
    nominal_capacity,
    read_cells,
    source_bounds,
    split_paths,
    targets,
)
from soh.cycle_data import sha256, verify_commit
from soh.metrics import summarize
from soh.constants import BENCHMARK_THREADS, TABPFN_ESTIMATORS, XJTU_PENG2026_BENCHMARK_SEEDS, XJTU_PENG2026_COMMIT
from soh.peng.evaluation import predict_fixed_batches


def run_unit(unit, dataset, batch, archived, paper, args, author):
    from tabpfn import TabPFNRegressor

    train_paths, test_paths = split_paths(args.data, dataset, batch, archived, author)
    train = read_cells(train_paths, archived, author)
    bounds = source_bounds(train)
    nominal = nominal_capacity(dataset, batch, author)
    y = targets(train, nominal)
    test = read_cells(test_paths, archived, author)
    cells, rows = cell_rows(test)
    train_x = build_features(train, *bounds, FEATURE_VIEWS, author, age_last=False)
    test_x = build_features(test, *bounds, FEATURE_VIEWS, author, age_last=False)
    predictions, prefix_deltas = [], []
    for seed in XJTU_PENG2026_BENCHMARK_SEEDS:
        ids, _ = author.subsample(np.arange(len(y)), y, author.context_cap, seed)
        if len(ids) != archived["n_train_rows"] or len(rows) != archived["n_test_rows"]:
            raise ValueError(f"Peng context or test count mismatch for {unit}")
        frame = pd.DataFrame(dict(seed=seed, cell=cells, original_row=rows))
        for view in FEATURE_VIEWS:
            model = TabPFNRegressor(model_path=args.checkpoint, device=args.device, random_state=seed,
                                    n_estimators=TABPFN_ESTIMATORS, ignore_pretraining_limits=True,
                                    fit_mode="fit_with_cache")
            model.fit(train_x[view][ids], y[ids])
            filler = train_x[view][np.resize(ids, args.chunk)]
            frame[view], delta = predict_fixed_batches(model, test_x[view], filler, audit=seed == 0)
            if seed == 0:
                prefix_deltas.append(dict(unit=unit, view=view, max_source_padding_delta=delta))
                if delta > 1e-5:
                    raise ValueError(f"Replacing other test queries changed a forecast by {delta} in {unit}/{view}")
            del model
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()
        frame["equal_blend"] = frame[list(FEATURE_VIEWS)].mean(axis=1)
        predictions.append(frame)
        print(f"{unit}: completed three views for seed {seed}", flush=True)
    truth = targets(test, nominal)
    records = []
    for frame in predictions:
        frame["target"] = truth
        for view in (*FEATURE_VIEWS, "equal_blend"):
            metrics, _ = summarize(cells, truth, frame[view].to_numpy())
            records.append(dict(unit=unit, seed=int(frame.seed.iloc[0]), model=view,
                                test_cells=len(test), **metrics, **paper))
    pd.concat(predictions).to_csv(args.output / f"{unit}_predictions.csv.gz", index=False)
    pd.DataFrame(prefix_deltas).to_csv(args.output / f"{unit}_prefix.csv", index=False)
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("author", "data", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--units", nargs="+")
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.chunk < 2:
        parser.error("--chunk must be at least two for the query-prefix check")
    verify_commit(args.author, XJTU_PENG2026_COMMIT)
    verify_commit(args.data.parent, WANG_DATA_COMMIT)
    author = author_api(args.author.resolve())
    splits, paper = article_archive(args.author)
    units = {name: (dataset, batch) for name, dataset, batch in author.data.FIT_UNITS}
    chosen = args.units if args.units else list(units)
    if len(set(chosen)) != len(chosen) or set(chosen) - units.keys():
        parser.error("Duplicate or unknown units")
    args.output.mkdir(parents=True, exist_ok=False)
    spec = dict(views=FEATURE_VIEWS, weights=[1 / 3] * 3, units=chosen, seeds=list(XJTU_PENG2026_BENCHMARK_SEEDS),
                checkpoint_sha256=sha256(args.checkpoint), chunk=args.chunk, device=args.device,
                precision="auto", fit_mode="fit_with_cache", context_cap=author.context_cap,
                peng_commit=XJTU_PENG2026_COMMIT, data_commit=WANG_DATA_COMMIT)
    (args.output / "protocol.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    torch.set_num_threads(BENCHMARK_THREADS)
    tables = []
    for unit in chosen:
        table = run_unit(unit, *units[unit], splits[unit], paper[unit], args, author)
        tables.append(table)
        pd.concat(tables).to_csv(args.output / "by_seed.csv", index=False)
    table = pd.concat(tables)
    cols = ["macro_rmse_pp", "macro_mape_pct", "peng_best_rmse_pp", "scored_rows", "test_cells"]
    table.groupby(["unit", "model"], sort=False)[cols].median().to_csv(args.output / "summary.csv")


if __name__ == "__main__":
    main()
