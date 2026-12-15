"""Compare charge-feature ExtraTrees with and without a causal per-cell anchor."""

import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from soh.constants import PROCESSED_RESULTS
from soh.metrics import pooled_scores
from soh.yohannes.chemistry_data import FOLDERS, build_split
from soh.yohannes.early_charge import ANCHOR_COUNT, FOREST, MAX_PER_CELL, features, fit_predict
from soh.yohannes.online_protocol import (MODES, load_author, read_plans, test_baseline, test_baselines,
                                         train_digest, validation_baselines, validation_reference)


def select_all(artifacts, output):
    author, loader = load_author(artifacts)
    reference = validation_baselines(PROCESSED_RESULTS)
    plans, audit = [], []
    for group in FOLDERS:
        for mode, protocol in MODES.items():
            x, meta, _ = build_split(author, group, mode, loader, parts=('train', 'valid'))
            rows = meta['valid']
            ref = validation_reference(reference, artifacts, rows, group, mode)
            baseline = (float(ref.our_val_rmse), float(ref.our_val_mape))
            options = []
            for name, anchored in [('trees', False), ('trees_anchor', True)]:
                metrics = pooled_scores(rows.target, fit_predict(x, meta, 'valid', anchored))
                options.append(dict(model=name, val_rmse=metrics[0], val_mape=metrics[1]))
            eligible = [r for r in options if r['val_rmse'] < baseline[0] and r['val_mape'] < baseline[1]]
            best = min(eligible, key=lambda r: (r['val_rmse'] / baseline[0] + r['val_mape'] / baseline[1], r['model'])) if eligible else None
            plans.append(dict(group=group, mode=mode, selected=best['model'] if best else 'baseline',
                              base_val_rmse=baseline[0], base_val_mape=baseline[1],
                              train_sha256=train_digest(x['train'], meta['train']), forest=FOREST,
                              max_per_cell=MAX_PER_CELL, anchor_count=ANCHOR_COUNT))
            audit.extend(dict(group=group, mode=mode, **r) for r in options)
            print(f'Validation complete: {group}/{mode}: {plans[-1]["selected"]}', flush=True)
    if len(plans) != len(FOLDERS) * len(MODES):
        raise ValueError('Incomplete plans')
    with (output / 'plan.json').open('x', encoding='utf-8') as stream:
        json.dump(plans, stream, indent=2, allow_nan=False)
        stream.write('\n')
    pd.DataFrame(audit).to_csv(output / 'validation.csv', index=False)


def score_all(artifacts, output):
    plans = read_plans(output / 'plan.json')
    if (output / 'comparison.csv').exists():
        raise FileExistsError('Refusing to overwrite an existing comparison')
    reference = test_baselines(PROCESSED_RESULTS)
    author, loader = load_author(artifacts)
    results = []
    for plan in plans:
        group, mode = plan['group'], plan['mode']
        if plan['forest'] != FOREST or plan['max_per_cell'] != MAX_PER_CELL or plan['anchor_count'] != ANCHOR_COUNT:
            raise ValueError('Frozen training settings changed')
        x, meta, _ = build_split(author, group, mode, loader, parts=('train', 'test'))
        if train_digest(x['train'], meta['train']) != plan['train_sha256']:
            raise ValueError(f'{group}/{mode}: training data changed')
        rows = meta['test']
        baseline = test_baseline(reference, artifacts, rows, group, mode)
        results_by_model = {'baseline': baseline}
        for name, anchored in [('trees', False), ('trees_anchor', True)]:
            results_by_model[name] = pooled_scores(rows.target, fit_predict(x, meta, 'test', anchored))
        result = dict(group=group, mode=mode, selected=plan['selected'], test_rows=len(rows), test_cells=rows.cell.nunique())
        for name, (rmse, mape) in results_by_model.items():
            result.update({name + '_rmse': rmse, name + '_mape': mape})
        result['selected_rmse'], result['selected_mape'] = results_by_model[plan['selected']]
        results.append(result)
        print(f'Test complete: {group}/{mode}', flush=True)
    pd.DataFrame(results).to_csv(output / 'comparison.csv', index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('select', 'score'), required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        (select_all if args.stage == 'select' else score_all)(args.artifacts.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
