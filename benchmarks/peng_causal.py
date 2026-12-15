"""Train history-aware regressors on Peng Table 10's strict-online cells and contexts."""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.metrics import summarize
from soh.causal_capacity import CANDIDATES, charge_views, fit_candidate
from soh.constants import (
    BENCHMARK_THREADS, SOH_SEARCH_FOLDS, XJTU_PENG2026_BENCHMARK_AUTHOR,
    XJTU_PENG2026_BENCHMARK_CSV_ROOT, XJTU_PENG2026_BENCHMARK_SEEDS, XJTU_PENG2026_COMMIT,
)
from soh.cycle_data import verify_commit
from soh.peng.data import (
    WANG_DATA_COMMIT,
    article_archive,
    author_api,
    cell_rows,
    nominal_capacity,
    read_cells,
    source_bounds,
    source_folds,
    split_paths,
    targets,
)
from soh.peng.evaluation import MEASURES, rank_source_predictions


def predictions(train, validation, author, nominal, seed, choices):
    lower, span = source_bounds(train)
    source_x = charge_views(train, lower, span)
    eval_x = charge_views(validation, lower, span)
    source_y = targets(train, nominal)
    cells, rows = cell_rows(train)
    ids, _ = author.subsample(np.arange(len(rows)), source_y, author.context_cap, seed)
    output = {}
    for candidate in choices:
        x = source_x[candidate.view][ids]
        model = fit_candidate(candidate, x, source_y[ids], cells[ids], rows[ids], seed)
        output[candidate.name] = model.predict(eval_x[candidate.view])
    return output, len(ids)


def choose(train, author, nominal):
    ids, _ = cell_rows(train)
    y = targets(train, nominal)
    oof = {c.name: np.full_like(y, np.nan) for c in CANDIDATES}
    splits = []
    for source, validation in source_folds(train):
        source_ids, val_ids = [cell.cell_id for cell in source], [cell.cell_id for cell in validation]
        predictions_val, context = predictions(source, validation, author, nominal, 0, CANDIDATES)
        for name, prediction in predictions_val.items():
            oof[name][np.isin(ids, val_ids)] = prediction
        splits.append(dict(source=source_ids, validation=val_ids, context=context))
    _, weights, objective, scores = rank_source_predictions(ids, y, oof)
    return weights, objective, splits, scores


def train_unit(unit, dataset, batch, archived, paper, data, author, folder, ablation=False):
    train_paths, test_paths = split_paths(data, dataset, batch, archived, author)
    nominal = nominal_capacity(dataset, batch, author)
    train = read_cells(train_paths, archived, author)
    folder.mkdir()
    if ablation:
        choices = [c for c in CANDIDATES if c.name in {"rbf_trend", "pi_rbf_trend"}]
        weights = {}
        selection = dict(fixed_ablation=[c.name for c in choices])
    else:
        weights, objective, splits, scores = choose(train, author, nominal)
        choices = [c for c in CANDIDATES if c.name in weights]
        selection = dict(weights=weights, oof_objective=objective, splits=splits)
        scores.to_csv(folder / "validation.csv", index_label="model")
    selection["test"] = [p.stem for p in test_paths]
    (folder / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(f"{unit} locked {weights or selection['fixed_ablation']}", flush=True)
    test = read_cells(test_paths, archived, author)
    cells, rows = cell_rows(test)
    outputs = {}
    for seed in XJTU_PENG2026_BENCHMARK_SEEDS:
        estimates, context = predictions(train, test, author, nominal, seed, choices)
        if context != archived["n_train_rows"] or len(rows) != archived["n_test_rows"]:
            raise ValueError(f"Peng context or test rows differ for {unit}")
        if ablation:
            outputs.update({(name, seed): estimate for name, estimate in estimates.items()})
        else:
            outputs["blend", seed] = sum(weights[k] * v for k, v in estimates.items())
    truth = targets(test, nominal)
    traces = pd.DataFrame(dict(cell=cells, original_row=rows, target=truth))
    records = []
    for (name, seed), estimate in outputs.items():
        metrics, _ = summarize(cells, truth, estimate)
        record = dict(unit=unit, seed=seed, test_cells=len(test), context=context, **metrics, **paper)
        if ablation:
            record["model"] = name
        records.append(record)
        traces[f"{name}_seed_{seed}" if ablation else f"seed_{seed}"] = estimate
    traces.to_csv(folder / "test_predictions.csv.gz", index=False)
    weights_rows = [dict(unit=unit, model=name, weight=value) for name, value in weights.items()]
    return records, weights_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, default=XJTU_PENG2026_BENCHMARK_AUTHOR)
    parser.add_argument("--data", type=Path, default=XJTU_PENG2026_BENCHMARK_CSV_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--units", nargs="+")
    parser.add_argument("--physics-ablation", action="store_true",
                        help="Evaluate the same trend RBF with physics strength 0 and 8, independently of blend selection.")
    args = parser.parse_args()
    verify_commit(args.author, XJTU_PENG2026_COMMIT)
    verify_commit(args.data.parent, WANG_DATA_COMMIT)
    author = author_api(args.author.resolve())
    archived, paper = article_archive(args.author)
    units = {unit: (dataset, batch) for unit, dataset, batch in author.data.FIT_UNITS}
    requested = args.units or list(units)
    if len(set(requested)) != len(requested) or set(requested) - units.keys():
        parser.error("Unknown or repeated unit")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        peng_commit=XJTU_PENG2026_COMMIT, data_commit=WANG_DATA_COMMIT, units=requested,
        reader="strict_online", source_scaler="all training cells in the current fold",
        context_cap=author.context_cap, selection_seed=0, folds=SOH_SEARCH_FOLDS,
        refit_seeds=list(XJTU_PENG2026_BENCHMARK_SEEDS), fixed_physics_ablation=args.physics_ablation,
        candidates=[asdict(c) for c in CANDIDATES],
        versions={package: version(package) for package in ("numpy", "scipy", "pandas", "scikit-learn")},
    )
    (args.output / "run.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    by_seed, weights = [], []
    with threadpool_limits(limits=BENCHMARK_THREADS):
        for unit in requested:
            rows, models = train_unit(unit, *units[unit], archived[unit], paper[unit], args.data, author,
                                      args.output / unit, args.physics_ablation)
            by_seed.extend(rows)
            weights.extend(models)
            pd.DataFrame(by_seed).to_csv(args.output / "by_seed.csv", index=False)
            if weights:
                pd.DataFrame(weights).to_csv(args.output / "weights.csv", index=False)
    keys = ["unit", "test_cells", "context", "scored_rows", "peng_best_model", "peng_best_rmse_pp"]
    if args.physics_ablation:
        keys.append("model")
    summary = pd.DataFrame(by_seed).groupby(keys, sort=False, as_index=False)[list(MEASURES)].median()
    summary["rmse_gain_vs_peng_best_pct"] = 100 * (1 - summary.macro_rmse_pp / summary.peng_best_rmse_pp)
    summary.to_csv(args.output / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
