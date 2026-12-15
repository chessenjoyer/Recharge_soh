"""Verify strict-online forecasts and export compact comparisons with Peng and the previous run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from soh.metrics import summarize
from soh.peng.data import (
    article_archive,
    author_api,
    build_features,
    nominal_capacity,
    read_cells,
    source_bounds,
    split_paths,
    targets,
)
from soh.peng.evaluation import MEASURES


def check_author_input(folder, author, data, dataset, batch, archived, seeds):
    """Check row identity, both published matrices, labels and the five sampled contexts."""
    author.data.DATA_ROOT = data.resolve()
    reference = author.data.load_fit_unit(dataset, batch, reader='strict_online')
    normalized = author.data.normalize_cells(reference.cells, 'source', reference.train_cells)
    paths = split_paths(data, dataset, batch, archived, author)
    train, test = [read_cells(items, archived, author) for items in paths]
    bounds = source_bounds(train)
    nominal = nominal_capacity(dataset, batch, author)
    for cells, original in ((train, reference.train_cells), (test, reference.test_cells)):
        if [c.cell_id for c in cells] != [c.cell_id for c in original]:
            raise ValueError(f'{folder.name}: difference in official cell identity or ordering')
        for cell, expected in zip(cells, original, strict=True):
            np.testing.assert_array_equal(cell.rows, expected.record_index)
            observed_y = targets([cell], nominal)
            matrices = build_features([cell], *bounds, ('raw', 'history'), author, age_last=False)
            np.testing.assert_array_equal(matrices['raw'], matrices['history'][:, :matrices['raw'].shape[1]])
            for view, actual_x in matrices.items():
                expected_x, expected_y, _ = author.assemble([expected], normalized, view, 'scaled200')
                np.testing.assert_allclose(actual_x, expected_x, atol=1e-12, rtol=0)
                np.testing.assert_allclose(observed_y, expected_y, atol=1e-12, rtol=0)
    y = np.concatenate([c.y for c in reference.train_cells])
    names = np.repeat([c.cell_id for c in reference.train_cells], [len(c.y) for c in reference.train_cells])
    rows = np.concatenate([c.record_index for c in reference.train_cells])
    contexts = json.loads((folder / 'contexts.json').read_bytes())
    pairs = []
    for seed in seeds:
        ids, _ = author.subsample(np.arange(len(y)), y, author.context_cap, seed)
        if sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest() != contexts[str(seed)]['sample_sha256']:
            raise ValueError(f'{folder.name}: source context differs for seed {seed}')
        ordered = ids[np.lexsort((rows[ids], names[ids]))]
        same = names[ordered[1:]] == names[ordered[:-1]]
        gaps = np.diff(rows[ordered])[same]
        pairs.append([np.count_nonzero(gaps == 1), np.count_nonzero((gaps > 0) & (gaps <= 8))])
    neural_pairs, rbf_pairs = np.median(pairs, axis=0).astype(int)
    return dict(source_cells=len(train), source_cycles=len(y), adjacent_training_pairs_median=neural_pairs,
                rbf_training_pairs_median=rbf_pairs)


def check_group(folder, previous, protocol):
    selection = json.loads((folder / 'selection.json').read_bytes())
    test = pd.read_csv(folder / 'test_predictions.csv.gz')
    seeds = protocol['seeds']
    if sorted(test.seed.unique()) != seeds or test.duplicated(['seed', 'cell', 'original_row']).any():
        raise ValueError(f'{folder.name}: absent seeds or duplicate test keys')
    valid = {name for fold in selection['folds'] for name in fold['valid']}
    holdout = set(selection['test_cells'])
    if valid & holdout or sorted(c for f in selection['folds'] for c in f['valid']) != sorted(valid):
        raise ValueError(f'{folder.name}: repeated or overlapping validation cells')
    for fold in selection['folds']:
        if set(fold['source']) != valid - set(fold['valid']) or set(fold['source']) & holdout:
            raise ValueError(f'{folder.name}: unexpected source fold')
    weights = selection['weights']
    if not 1 <= len(weights) <= 5 or min(weights.values()) <= 0 or not np.isclose(sum(weights.values()), 1):
        raise ValueError(f'{folder.name}: invalid weights')
    # Neural predictions were weighted in float32 before export; CSV is read as float64.
    np.testing.assert_allclose(test.heldout_blend, sum(test[k] * v for k, v in weights.items()),
                               atol=2 * np.finfo(np.float32).eps, rtol=0)
    np.testing.assert_array_equal(test.heldout_single, test[selection['single']])
    scores = pd.read_csv(folder / 'by_seed.csv').set_index(['seed', 'model'], verify_integrity=True)
    expected = pd.read_csv(previous / folder.name / 'test_predictions.csv.gz').set_index(['cell', 'original_row'], verify_integrity=True)
    for seed, frame in test.groupby('seed'):
        frame = frame.set_index(['cell', 'original_row'], verify_integrity=True)
        if not frame.index.equals(expected.index):
            raise ValueError(f'{folder.name}: different test rows from previous run')
        np.testing.assert_allclose(frame.target, expected.target, atol=6e-10, rtol=0)
        for model in [*selection['refit'], 'heldout_blend', 'heldout_single']:
            metrics, _ = summarize(frame.index.get_level_values('cell').to_numpy(), frame.target.to_numpy(), frame[model].to_numpy())
            np.testing.assert_allclose([metrics[m] for m in MEASURES], scores.loc[(seed, model), list(MEASURES)].to_numpy(float), atol=2e-7, rtol=0)
    oof = pd.read_csv(folder / 'oof_scores.csv').set_index('model')
    if oof.objective.idxmin() != selection['single'] or set(oof.index) != {t['name'] for t in protocol['trials']}:
        raise ValueError(f'{folder.name}: incomplete candidate set or incorrect single')
    source = pd.read_csv(folder / 'oof_predictions.csv.gz')
    if set(source.cell) != valid or source.duplicated(['cell','original_row']).any():
        raise ValueError(f'{folder.name}: OOF records differ from the training roster')
    for name in oof.index:
        values, _ = summarize(source.cell.to_numpy(), source.target.to_numpy(), source[name].to_numpy())
        np.testing.assert_allclose([values[m] for m in MEASURES], oof.loc[name, list(MEASURES)].to_numpy(float), atol=2e-7, rtol=0)
    oof_blend = sum(w * source[k].to_numpy() for k, w in weights.items())
    values, _ = summarize(source.cell.to_numpy(), source.target.to_numpy(), oof_blend)
    oof_objective = np.mean([values[m] / oof.loc['ridge', m] for m in MEASURES])
    np.testing.assert_allclose(oof_objective, selection['oof_objective'], atol=2e-7, rtol=0)
    stats = scores.groupby('model')[list(MEASURES)].median()
    best_family = set(oof.groupby('family').objective.idxmin())
    if set(selection['refit']) != best_family | set(weights) | {'pi_rbf_trend', 'rbf_trend'}:
        raise ValueError(f'{folder.name}: unexpected final refit shortlist')
    details = oof.join(stats, lsuffix='_oof', rsuffix='_test').assign(
        family_winner=lambda x: x.index.isin(best_family), blend_weight=lambda x: x.index.map(weights).fillna(0))
    base = scores.iloc[0]
    record = dict(unit=folder.name, peng_best_model=base.peng_best_model, peng_rmse_pp=base.peng_best_rmse_pp,
                  test_cells=int(base.test_cells), cycles=int(base.scored_rows), context_rows=int(base.context), selected_single=selection['single'],
                  single_rmse_pp=stats.loc['heldout_single', MEASURES[0]], single_mape_pct=stats.loc['heldout_single', MEASURES[1]],
                  blend_rmse_pp=stats.loc['heldout_blend', MEASURES[0]], blend_mape_pct=stats.loc['heldout_blend', MEASURES[1]],
                  components=json.dumps(weights, sort_keys=True, separators=(',', ':')))
    return record, details.reset_index().assign(unit=folder.name), scores.reset_index()


def diagnostics(summary, trials, by_seed):
    names = trials.set_index('model').family.to_dict()
    display = dict(linear='Ridge', spline='Сплайны + Ridge', rbf='RBF + Ridge, включая λ=8',
                   histgb='HistGradientBoosting', catboost='CatBoost', wang='Сеть Wang',
                   kan='KAN Liu', tabpfn='TabPFN v3')
    both = (summary.blend_rmse_pp < summary.single_rmse_pp) & (summary.blend_mape_pct < summary.single_mape_pct)
    lines = ['# Что вошло в ансамбли Peng', '',
             f'Ансамбль дал меньший RMSE, чем опубликованный минимум Peng, в {(summary.blend_rmse_pp < summary.peng_rmse_pp).sum()} из {len(summary)} групп. '
             f'Относительно выбранной по OOF одиночной модели смесь уменьшила одновременно RMSE и MAPE в {both.sum()} группах. '
             f'Среднее по группам для ансамбля равно {summary.blend_rmse_pp.mean():.4f} п.п. RMSE и {summary.blend_mape_pct.mean():.4f}% MAPE. '
             'В этом среднем каждая группа имеет одинаковый вес.', '',
             '| Семейство | Победило как одиночная модель на OOF | Вошло в ансамбль групп | Средний суммарный вес по всем группам |',
             '|---|---:|---:|---:|']
    for family, group in trials.groupby('family'):
        weights = group.groupby('unit').blend_weight.sum()
        wins = (summary.selected_single.map(names) == family).sum()
        lines.append(f'| {display[family]} | {wins} | {(weights > 0).sum()} | {weights.mean():.1%} |')
    used = trials[trials.blend_weight > 0]
    net = used[used.family.isin(['wang','kan'])]
    lines.extend(['', 'Веса разных вариантов одного семейства сложены. Для отсутствующего семейства вес равен нулю. '
                  f'Нейросеть со штрафами PDE и направления вошла в {net[net.model.str.endswith("_pi")].unit.nunique()} групп, '
                  f'нейросеть с одним лоссом по данным — в {net[net.model.str.endswith("_data")].unit.nunique()}, '
                  f'RBF со штрафом λ=8 — в {used[used.model == "pi_rbf_trend"].unit.nunique()}.', '',
                  '## Состав по группам', '', '| Группа | Лучшая одиночная по OOF | Компоненты и веса |', '|---|---|---|'])
    for row in summary.itertuples():
        weights = sorted(json.loads(row.components).items(), key=lambda pair: -pair[1])
        members = ' + '.join(f'`{name}` {w:.2%}' for name,w in weights)
        lines.append(f'| {row.unit} | `{row.selected_single}` | {members} |')
    lines.extend(['', '## Парный эффект штрафа физической направленности', '',
                  'При каждом seed модели используют одинаковые Trend-признаки, контекст и центры RBF. '
                  'Отрицательная разница RMSE или MAPE означает, что штраф снизил ошибку. '
                  'В двух центральных столбцах показана разница медиан пяти запусков. Последний столбец считает парные выигрыши внутри отдельных запусков.', '',
                  '| Группа | Доступные пары NN / RBF¹ | Δ RMSE (λ=8 минус 0), п.п. | Δ MAPE (λ=8 минус 0), п.п. MAPE | Обе медианы уменьшились | Обе ошибки уменьшились, seed из 5 |',
                  '|---|---:|---:|---:|:---:|---:|'])
    for row in summary.itertuples():
        unit = row.unit
        scores = by_seed[by_seed.unit == unit].set_index(['model','seed'])[list(MEASURES)]
        penalized, plain = scores.loc['pi_rbf_trend'], scores.loc['rbf_trend']
        delta = penalized.median() - plain.median()
        wins = ((penalized - plain) < 0).all(axis=1).sum()
        lines.append(f"| {unit} | {row.adjacent_training_pairs_median} / {row.rbf_training_pairs_median} | {delta.iloc[0]:+.4f} | {delta.iloc[1]:+.4f} | {'да' if (delta < 0).all() else 'нет'} | {wins} |")
    lines.extend(['', '¹ Медианное число пар в пяти финальных обучающих контекстах по 2048 наблюдений или меньше. Для направленного нейросетевого штрафа нужны соседние исходные циклы одной ячейки. В RBF разрешён промежуток от одного до восьми циклов.'])
    return '\n'.join(lines)+'\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('run', 'previous', 'comparisons', 'output', 'author', 'data'):
        p.add_argument('--'+flag, type=Path, required=True)
    args = p.parse_args()
    protocol = json.loads((args.run / 'protocol.json').read_bytes())
    author = author_api(args.author.resolve())
    archived, _ = article_archive(args.author)
    units = {unit: (dataset,batch) for unit,dataset,batch in author.data.FIT_UNITS}
    records, candidates, per_seed = [], [], []
    for unit in protocol['units']:
        record, details, seeds = check_group(args.run / unit, args.previous, protocol)
        record.update(check_author_input(args.run / unit, author, args.data, *units[unit], archived[unit], protocol['seeds']))
        records.append(record)
        candidates.append(details)
        per_seed.append(seeds)
    prior = pd.read_csv(args.comparisons)[['unit','original_rmse_pp','causal_rmse_pp','causal_mape_pct','tabpfn_rmse_pp']]
    summary = pd.DataFrame(records).merge(prior, on='unit', how='left', validate='one_to_one')
    if summary.isna().any().any():
        raise ValueError('Missing comparison')
    for benchmark in ('peng', 'causal', 'single'):
        summary[f'gain_vs_{benchmark}_pct'] = 100 * (1 - summary.blend_rmse_pp / summary[f'{benchmark}_rmse_pp'])
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / 'peng_tuned_comparison.csv', index=False)
    trials = pd.concat(candidates, ignore_index=True)
    refits = pd.concat(per_seed, ignore_index=True)[['unit', 'model', 'seed', *MEASURES]]
    trials = trials.rename(columns={'scored_rows':'source_cycles_oof'})
    trials[['unit', *[c for c in trials if c != 'unit']]].to_csv(args.output / 'peng_tuned_trials.csv', index=False)
    refits.to_csv(args.output / 'peng_tuned_by_seed.csv', index=False)
    (args.output / 'peng_tuned_diagnostics.md').write_text(diagnostics(summary, trials, refits), encoding='utf-8')
    (args.output / 'peng_tuned_protocol.json').write_text(json.dumps(protocol, indent=2)+'\n', encoding='utf-8')
    print(summary[['unit','peng_rmse_pp','causal_rmse_pp','single_rmse_pp','blend_rmse_pp','blend_mape_pct']].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
