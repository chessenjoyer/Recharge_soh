"""Fit the ReCharge blend on the strict-online splits and contexts of Peng Table 10."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from soh.cycle_data import sha256, verify_commit
from soh.constants import (
    BENCHMARK_THREADS, LIU_SNAPSHOT, PROJECT_ROOT, XJTU_PENG2026_BENCHMARK_AUTHOR,
    XJTU_PENG2026_BENCHMARK_CSV_ROOT, XJTU_PENG2026_BENCHMARK_SEEDS, XJTU_PENG2026_COMMIT,
)
from soh.peng.data import (
    Cell,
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
from soh.peng.evaluation import MEASURES, score_refits, summarize_seeds
from soh.peng.selection import candidates, fit_candidate, select_models
from soh.soh_models import pinned_kan, predict_model, save_model


def run_unit(unit, dataset, batch, archived, paper, args, author, kan):
    train_paths, test_paths = split_paths(args.data, dataset, batch, archived, author)
    nominal = nominal_capacity(dataset, batch, author)
    train = read_cells(train_paths, archived, author)
    train_cells, train_cycles = cell_rows(train)
    choices = candidates(args.tabpfn_checkpoint is not None)
    best, weights, objective, ranking, folds, train_y = select_models(train, nominal, choices, args, author, kan)
    folder = args.output / unit
    folder.mkdir()
    selection = dict(best_single=best, weights=weights, objective=objective, folds=folds,
                     test_cells=[p.stem for p in test_paths], model_views={name: choices[name][1] for name in weights})
    (folder / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    ranking.to_csv(folder / "validation_ranking.csv", index_label="model")
    lower, span = source_bounds(train)
    np.savez_compressed(folder / "source_scaler.npz", lower=lower, span=span)
    views = tuple(dict.fromkeys(choices[name][1] for name in weights))
    train_x = build_features(train, lower, span, views, author)
    print(f"{unit}: locked blend {weights} before reading test inputs", flush=True)
    test = read_cells(test_paths, archived, author)
    test_cells, test_cycles = cell_rows(test)
    if len(test_cycles) != archived["n_test_rows"]:
        raise ValueError(f"Incorrect held-out row count in {unit}")
    test_x = build_features(test, lower, span, views, author)
    records = []
    for seed in XJTU_PENG2026_BENCHMARK_SEEDS:
        ids, _ = author.subsample(np.arange(len(train_y)), train_y, author.context_cap, seed)
        if len(ids) != archived["n_train_rows"]:
            raise ValueError(f"Context size differs from Peng in {unit}")
        predictions = {}
        for name in weights:
            config, view = choices[name]
            model = fit_candidate(config, train_x[view], train_y, train_cells, train_cycles, ids, seed, args, kan)
            predictions[name] = predict_model(model, test_x[view]).astype(float)
            model_dir = folder / f"seed_{seed}" / name
            model_dir.mkdir(parents=True)
            save_model(model, model_dir)
        blend = sum(weights[name] * prediction for name, prediction in predictions.items())
        records.append((seed, ids, predictions[best], blend))
        print(f"{unit}: refit seed {seed}", flush=True)

    # Test capacity is first read after fixing all predictions, including all seed refits.
    truth = targets(test, nominal)
    return score_refits(folder, unit, records, test_cells, test_cycles, truth, paper)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, default=XJTU_PENG2026_BENCHMARK_AUTHOR)
    parser.add_argument("--data", type=Path, default=XJTU_PENG2026_BENCHMARK_CSV_ROOT)
    parser.add_argument("--kan-source", type=Path, default=PROJECT_ROOT / "artifacts" / LIU_SNAPSHOT)
    parser.add_argument("--tabpfn-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--units", nargs="+")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.epochs < 1 or args.selection_seed < 0:
        parser.error("Use positive epochs and a non-negative selection seed")
    verify_commit(args.author, XJTU_PENG2026_COMMIT)
    verify_commit(args.data.parent, WANG_DATA_COMMIT)
    author = author_api(args.author.resolve())
    splits, paper = article_archive(args.author)
    available = {unit: (dataset, batch) for unit, dataset, batch in author.data.FIT_UNITS}
    units = list(available) if args.units is None else list(dict.fromkeys(args.units))
    if set(units) - available.keys():
        parser.error(f"Unknown units: {set(units) - available.keys()}")
    kan = pinned_kan(args.kan_source)
    args.device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = dict(peng_commit=XJTU_PENG2026_COMMIT, wang_data_commit=WANG_DATA_COMMIT, units=units,
                      reader="strict_online", normalization="source", context_cap=author.context_cap,
                      selection_seed=args.selection_seed, refit_seeds=list(XJTU_PENG2026_BENCHMARK_SEEDS),
                      epochs=args.epochs, device=str(args.device), candidates=list(candidates(args.tabpfn_checkpoint is not None)),
                      tabpfn_sha256=sha256(args.tabpfn_checkpoint) if args.tabpfn_checkpoint else None)
    (args.output / "run.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    torch.set_num_threads(BENCHMARK_THREADS)
    with threadpool_limits(limits=BENCHMARK_THREADS):
        rows = [run_unit(unit, *available[unit], splits[unit], paper[unit], args, author, kan) for unit in units]
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(args.output / "metrics_by_seed.csv", index=False)
    summary = summarize_seeds(table)
    summary.to_csv(args.output / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
