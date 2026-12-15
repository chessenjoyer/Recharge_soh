"""Freeze kernel-ensemble choices on validation cells, then score held-out cells."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.yohannes.online_protocol import MODES, check_rows, load_author, read_plans, train_digest
from soh.matched_validation import add_neural_validation
from soh.constants import PROCESSED_RESULTS
from soh.metrics import pooled_scores
from soh.yohannes.chemistry_data import FOLDERS, build_split
from soh.yohannes.kernel_blend import KERNEL, blend, select
from soh.yohannes.kernel_health import KernelSettings, predict_split


def weights_for(artifacts, group, mode):
    folder = artifacts / 'soh_yohannes_online_neural_dec01' / group / mode
    plan = json.loads((folder / 'blend.json').read_bytes())
    return folder, plan


def validation_frame(artifacts, author, group, mode, plan, folder):
    stem = artifacts / 'yohannes_chemistry_refit/blend_inputs' / f'{group}_{mode}'
    valid = pd.read_csv(str(stem) + '_valid.csv.gz')
    neural = {name: width for name, width in plan['widths'].items() if name in plan['weights']}
    add_neural_validation(valid, folder, neural)
    if 'IAW-PI-EKAN' in plan['weights']:
        sys.path.insert(0, str(author.resolve()))
        try:
            from model.pi_ekan import PIEfficientKAN
        finally:
            sys.path.pop(0)
        model = PIEfficientKAN([8, 20, 1]).eval()
        model.load_state_dict(torch.load(artifacts / 'yohannes_author_refit' / group / 'solution_u.pth',
                                         weights_only=True, map_location='cpu'))
        x = torch.from_numpy(np.load(str(stem) + '_valid.npy', allow_pickle=False))
        with torch.inference_mode():
            valid['IAW-PI-EKAN'] = torch.cat([model(chunk) for chunk in x.split(512)]).numpy().ravel()
    return valid


def select_all(artifacts, output, kernel_plan):
    author, loader = load_author(artifacts)
    references = pd.read_csv(PROCESSED_RESULTS / 'selections/protocol_validation.csv').set_index(['protocol', 'group'])
    frozen_kernel = {(p['group'], p['mode']): p for p in read_plans(kernel_plan)}
    plans, audit = [], []
    for group in FOLDERS:
        for mode, protocol in MODES.items():
            folder, original = weights_for(artifacts, group, mode)
            x, meta, _ = build_split(author, group, mode, loader, parts=('train', 'valid'))
            valid = validation_frame(artifacts, author, group, mode, original, folder)
            check_rows(meta['valid'], valid)
            ref = references.loc[(protocol, group)]
            if len(valid) != ref.validation_rows or valid.cell.nunique() != ref.validation_cells:
                raise ValueError(f'{group}/{mode}: unexpected validation cohort')
            base = pooled_scores(valid.target, blend(valid, original['weights']))
            np.testing.assert_allclose(base, [ref.our_val_rmse, ref.our_val_mape], rtol=0, atol=3e-5)
            frozen = frozen_kernel[(group, mode)]
            digest = train_digest(x['train'], meta['train'])
            if digest != frozen['train_sha256']:
                raise ValueError(f'{group}/{mode}: kernel training data changed')
            settings = KernelSettings(frozen['trend'], frozen['length_scale'])
            kernel = predict_split(settings, x, meta, 'valid')
            selected, rows = select(valid, kernel, original['weights'])
            audit.extend(dict(group=group, mode=mode, **{k: v for k, v in row.items() if k != 'weights'},
                              weights=json.dumps(row['weights'], sort_keys=True)) for row in rows)
            plans.append(dict(group=group, mode=mode, trend=settings.trend, length_scale=settings.length_scale,
                              train_sha256=digest, base_weights=original['weights'], **selected))
            print(f'Validation complete: {group}/{mode}, kernel share {selected["share"]}', flush=True)
    expected = len(FOLDERS) * len(MODES)
    if len(plans) != expected:
        raise ValueError('Incomplete validation plans')
    # Keep the original plan for subsequent test runs.
    with (output / 'plan.json').open('x', encoding='utf-8') as stream:
        json.dump(plans, stream, indent=2, allow_nan=False)
        stream.write('\n')
    pd.DataFrame(audit).to_csv(output / 'validation.csv', index=False)


def score_all(artifacts, output):
    plans = read_plans(output / 'plan.json')
    if (output / 'comparison.csv').exists():
        raise FileExistsError('Refusing to overwrite an existing test comparison')
    author, loader = load_author(artifacts)
    release = pd.read_csv(PROCESSED_RESULTS / 'online_neural_blends/comparisons.csv').set_index(['protocol', 'group'])
    results = []
    for plan in plans:
        group, mode = plan['group'], plan['mode']
        folder, original = weights_for(artifacts, group, mode)
        if original['weights'] != plan['base_weights']:
            raise ValueError(f'{group}/{mode}: ensemble weights changed after validation')
        x, meta, _ = build_split(author, group, mode, loader, parts=('train', 'test'))
        if train_digest(x['train'], meta['train']) != plan['train_sha256']:
            raise ValueError(f'{group}/{mode}: kernel training data changed')
        test = pd.read_csv(folder / 'predictions.csv.gz')
        check_rows(meta['test'], test)
        base_prediction = blend(test, plan['base_weights'])
        np.testing.assert_allclose(base_prediction, test.selected, rtol=0, atol=1e-7)
        base = pooled_scores(test.target, base_prediction)
        published = release.loc[(MODES[mode], group)]
        np.testing.assert_allclose(base, [published.our_rmse, published.our_mape], rtol=0, atol=3e-5)
        kernel = None
        if plan['share']:
            kernel = predict_split(KernelSettings(plan['trend'], plan['length_scale']), x, meta, 'test')
        result = pooled_scores(test.target, blend(test, plan['weights'], kernel))
        results.append(dict(group=group, mode=mode, share=plan['share'], test_rows=len(test),
                            test_cells=test.cell.nunique(), base_rmse=base[0], base_mape=base[1],
                            selected_rmse=result[0], selected_mape=result[1]))
        print(f'Test complete: {group}/{mode}', flush=True)
    pd.DataFrame(results).to_csv(output / 'comparison.csv', index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('select', 'score'), required=True)
    parser.add_argument('--kernel-plan', type=Path, default=PROCESSED_RESULTS / 'yohannes_kernel/plan.json',
                        help='Kernel configurations frozen on validation by benchmarks.yohannes_kernel')
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if args.stage == 'select':
            select_all(args.artifacts.resolve(), args.output.resolve(), args.kernel_plan)
        else:
            score_all(args.artifacts.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
