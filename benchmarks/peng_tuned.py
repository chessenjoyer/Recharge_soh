"""Retrain and tune strict-online models on Peng's eleven Table 10 splits."""

import argparse
from dataclasses import asdict
from importlib import import_module
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits

from soh.cycle_data import sha256, verify_commit
from soh.metrics import summarize
from soh.causal_capacity import charge_views
from soh.constants import SOH_SEARCH_FOLDS, TABPFN_V3_SHA256, XJTU_PENG2026_BENCHMARK_SEEDS, XJTU_PENG2026_COMMIT
from soh.peng.data import (
    WANG_DATA_COMMIT,
    article_archive,
    author_api,
    build_features,
    cell_rows,
    nominal_capacity,
    read_cells,
    source_bounds,
    source_folds,
    split_paths,
    targets,
    training_context,
)
from soh.peng.evaluation import MEASURES, rank_source_predictions
from soh.peng.tuned_models import candidate_grid, predict_trial
from soh.soh_models import pinned_kan


def save_json(path, values):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def views(cells, bounds, author, trials):
    result = charge_views(cells, *bounds)
    if any(t.view == 'peng_history' for t in trials):
        history = build_features(cells, *bounds, ('history',), author, age_last=False)['history']
        result['peng_history'] = history
        # Peng History starts with the complete Raw matrix in the published column order.
        result['peng_raw'] = history[:, :result['raw'].shape[1]]
    else:
        result['peng_raw'] = build_features(cells, *bounds, ('raw',), author, age_last=False)['raw']
    return result


def fit_predict(train, query, nominal, author, trials, seed, args, kan):
    bounds = source_bounds(train)
    x, query_x = views(train, bounds, author, trials), views(query, bounds, author, trials)
    y = targets(train, nominal)
    cells, rows = cell_rows(train)
    ids, manifest = training_context(author, y, seed)
    output = {trial.name: predict_trial(trial, x[trial.view][ids], y[ids], cells[ids], rows[ids],
                                        query_x[trial.view], seed, args, kan) for trial in trials}
    return output, manifest


def select(train, nominal, author, grid, args, kan, folder):
    ids, _ = cell_rows(train)
    y = targets(train, nominal)
    pred = {trial.name: np.full(len(y), np.nan) for trial in grid}
    folds = []
    for i, (source, valid) in enumerate(source_folds(train)):
        valid_ids, _ = cell_rows(valid)
        mask = np.isin(ids, valid_ids)
        if not np.array_equal(ids[mask], valid_ids):
            raise ValueError("Fold or prediction row mismatch")
        forecasts, context = fit_predict(source, valid, nominal, author, grid, 0, args, kan)
        for name, values in forecasts.items():
            pred[name][mask] = values
        folds.append(dict(source=[c.cell_id for c in source], valid=[c.cell_id for c in valid], **context))
        print(f"{folder.name} completed source fold {i+1}/{SOH_SEARCH_FOLDS}", flush=True)
    best, weights, objective, scores = rank_source_predictions(ids, y, pred)
    scores.index.name = 'model'
    scores.insert(0, 'family', [t.family for t in grid])
    shortlist = set(scores.groupby('family').objective.idxmin()) | set(weights) | {'pi_rbf_trend', 'rbf_trend', best}
    scores.to_csv(folder / "oof_scores.csv")
    trace = pd.DataFrame(pred)
    trace.insert(0, "target", y)
    trace.insert(0, "original_row", cell_rows(train)[1])
    trace.insert(0, "cell", ids)
    trace.to_csv(folder / "oof_predictions.csv.gz", index=False, float_format="%.10g")
    return dict(single=best, weights=weights, oof_objective=objective, folds=folds, refit=sorted(shortlist))


def run_unit(unit, dataset, batch, archived, paper, args, author, kan, grid):
    folder = args.output / unit
    folder.mkdir(exist_ok=args.resume)
    train_paths, test_paths = split_paths(args.data, dataset, batch, archived, author)
    nominal = nominal_capacity(dataset, batch, author)
    train = read_cells(train_paths, archived, author)
    selection_file = folder / 'selection.json'
    if args.resume and all((folder / name).is_file() for name in
                           ('selection.json', 'oof_scores.csv', 'oof_predictions.csv.gz')):
        selected = json.loads(selection_file.read_bytes())
        if selected['test_cells'] != [p.stem for p in test_paths]:
            raise ValueError(f'Test roster changed for {unit}')
    else:
        selected = select(train, nominal, author, grid, args, kan, folder)
        selected['test_cells'] = [p.stem for p in test_paths]
        save_json(selection_file, selected)
    print(f"{unit} locked {selected['weights']}", flush=True)
    test = read_cells(test_paths, archived, author)
    cells, rows = cell_rows(test)
    trials = [t for t in grid if t.name in selected['refit']]
    estimates, contexts = {}, {}
    for seed in XJTU_PENG2026_BENCHMARK_SEEDS:
        pred, context = fit_predict(train, test, nominal, author, trials, seed, args, kan)
        if context['rows'] != archived['n_train_rows'] or len(rows) != archived['n_test_rows']:
            raise ValueError(f"Published row count mismatch in {unit}")
        pred['heldout_single'] = pred[selected['single']]
        pred['heldout_blend'] = sum(w * pred[k] for k, w in selected['weights'].items())
        estimates[seed], contexts[seed] = pred, context
        print(f"{unit} completed test refit {seed}", flush=True)
    save_json(folder / "contexts.json", contexts)
    truth = targets(test, nominal)
    metrics, traces = [], []
    for seed, forecasts in estimates.items():
        frame = pd.DataFrame(dict(seed=seed, cell=cells, original_row=rows, target=truth))
        for name, values in forecasts.items():
            scores, _ = summarize(cells, truth, values)
            metrics.append(dict(unit=unit, model=name, seed=seed, test_cells=len(test), context=contexts[seed]['rows'], **scores, **paper))
            frame[name] = values
        traces.append(frame)
    pd.concat(traces, ignore_index=True).to_csv(folder / 'test_predictions.csv.gz', index=False, float_format='%.10g')
    staged = folder / 'by_seed.tmp'
    pd.DataFrame(metrics).to_csv(staged, index=False)
    staged.replace(folder / 'by_seed.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('author', 'data', 'kan-source', 'checkpoint', 'output'):
        parser.add_argument('--' + flag, required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--units', nargs='+')
    parser.add_argument('--resume', action='store_true', help='Resume a stopped run with the same protocol and frozen selections.')
    args = parser.parse_args()
    import_module('tabpfn')  # Check the optional dependency before fitting the grid.
    checkpoint_hash = sha256(args.checkpoint)
    if checkpoint_hash != TABPFN_V3_SHA256:
        parser.error('Expected the published default TabPFN v3 regressor checkpoint')
    verify_commit(args.author, XJTU_PENG2026_COMMIT)
    verify_commit(args.data.parent, WANG_DATA_COMMIT)
    author, kan = author_api(args.author.resolve()), pinned_kan(args.kan_source)
    archived, published = article_archive(args.author)
    units = {unit: (dataset, batch) for unit, dataset, batch in author.data.FIT_UNITS}
    chosen = args.units or list(units)
    if len(set(chosen)) != len(chosen) or set(chosen) - units.keys():
        parser.error('Duplicate or unknown units')
    grid = candidate_grid()
    args.output.mkdir(parents=True, exist_ok=args.resume)
    protocol = dict(peng_commit=XJTU_PENG2026_COMMIT, wang_commit=WANG_DATA_COMMIT,
              checkpoint_sha256=checkpoint_hash, selection_seed=0, folds=SOH_SEARCH_FOLDS,
              seeds=list(XJTU_PENG2026_BENCHMARK_SEEDS), units=chosen, trials=[asdict(t) for t in grid],
              device=args.device, threads=args.threads, objective='mean of macro RMSE and MAPE relative to source OOF Ridge',
              versions={key: version(key) for key in ('scikit-learn', 'torch', 'tabpfn', 'catboost', 'numpy')},
              context_cap=author.context_cap, scaler='source cells only', query_batch='256 with training fillers for TabPFN')
    protocol_file = args.output / 'protocol.json'
    torch.set_num_threads(args.threads)
    tables = []
    with FileLock(args.output / '.run.lock', timeout=0), threadpool_limits(limits=args.threads):
        if args.resume and protocol_file.exists():
            if json.loads(protocol_file.read_bytes()) != protocol:
                parser.error('Saved run has a different protocol')
        else:
            if args.resume and any(p.name != '.run.lock' for p in args.output.iterdir()):
                parser.error('Missing protocol for an existing experiment')
            save_json(protocol_file, protocol)
        for unit in chosen:
            metric_file = args.output / unit / 'by_seed.csv'
            complete = all((metric_file.parent / name).is_file() for name in
                           ('by_seed.csv', 'test_predictions.csv.gz', 'contexts.json', 'selection.json',
                            'oof_scores.csv', 'oof_predictions.csv.gz'))
            if not args.resume or not complete:
                run_unit(unit, *units[unit], archived[unit], published[unit], args, author, kan, grid)
            group = pd.read_csv(metric_file)
            if set(group.loc[group.model == 'heldout_blend','seed']) != set(XJTU_PENG2026_BENCHMARK_SEEDS):
                raise ValueError(f'Incomplete refits in {unit}')
            tables.append(group)
            scores = pd.concat(tables, ignore_index=True)
            scores.to_csv(args.output / 'by_seed.csv', index=False)
            cols = [*MEASURES, 'scored_rows', 'test_cells', 'context', 'peng_best_rmse_pp']
            scores.groupby(['unit', 'model'], sort=False)[cols].median().to_csv(args.output / 'summary.csv')


if __name__ == '__main__':
    main()
