import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from benchmarks.yohannes_early_anchor import features, fit_predict
from soh.yohannes.chemistry_data import FOLDERS, SIGNALS, build_split


def test_anchor_is_causal_separate_per_cell_and_uses_no_targets():
    raw = np.repeat(np.arange(8, dtype=float)[:, None], 7, axis=1)
    x = np.column_stack((raw, np.arange(8)))
    rows = pd.DataFrame({'cell': ['a'] * 6 + ['b'] * 2, 'cycle': [0, 1, 2, 3, 4, 5, 0, 1], 'target': np.ones(8)})
    before = features(x, rows, True)
    # First sample references itself; the second references the mean of the first two.
    np.testing.assert_allclose(before[0, 8:], 0.)
    np.testing.assert_allclose(before[1, 8:], .5)
    np.testing.assert_allclose(before[5, 8:], 3.)
    np.testing.assert_allclose(before[6, 8:], 0.)
    changed = x.copy()
    changed[3:6, :7] += 100
    rows.target = 9.
    after = features(changed, rows, True)
    np.testing.assert_array_equal(before[:3], after[:3])
    np.testing.assert_array_equal(before[6:], after[6:])


def test_repeated_cell_and_unordered_cycles_are_rejected():
    x = np.zeros((3, 8))
    with pytest.raises(ValueError, match='contiguous'):
        features(x, pd.DataFrame({'cell': ['a', 'b', 'a'], 'cycle': [0, 0, 1]}), True)
    with pytest.raises(ValueError, match='increasing'):
        features(x, pd.DataFrame({'cell': ['a'] * 3, 'cycle': [0, 2, 1]}), True)


def test_heldout_targets_do_not_affect_predictions():
    rng = np.random.default_rng(42)
    x = {'train': rng.normal(size=(30, 8)), 'test': rng.normal(size=(10, 8))}
    meta = {'train': pd.DataFrame({'cell': ['a'] * 15 + ['b'] * 15,
                                   'cycle': list(range(15)) * 2, 'target': rng.uniform(.7, 1, 30)}),
            'test': pd.DataFrame({'cell': ['c'] * 10, 'cycle': range(10), 'target': np.ones(10)})}
    before = fit_predict(x, meta, 'test', True)
    meta['test']['target'] = 999.
    np.testing.assert_array_equal(before, fit_predict(x, meta, 'test', True))


@pytest.mark.parametrize('command', ['anchor', 'kernel'])
def test_selection_does_not_read_missing_test_cell(tmp_path, monkeypatch, command):
    from benchmarks import yohannes_early_anchor, yohannes_kernel

    cli = yohannes_early_anchor if command == 'anchor' else yohannes_kernel
    author = tmp_path / 'author'
    directory = author / 'DataSet' / FOLDERS['NCM'] / 'PS-BO Window Selected'
    directory.mkdir(parents=True)
    loader = SimpleNamespace(
        get_dataset_config=lambda *args, **kwargs: {'nominal_capacity': 2., 'is_already_normalized': False},
        perform_cell_split=lambda cfg: [['train'], ['valid'], ['missing_test']],
        DataProcessor=lambda args: None,
    )
    rng = np.random.default_rng(42)
    for cell in ('train', 'valid'):
        pd.DataFrame(rng.normal(size=(15, 7)), columns=SIGNALS).assign(Capacity=1.9).to_csv(directory / f'{cell}.csv', index=False)
    assert not (directory / 'missing_test.csv').exists()
    _, meta, _ = build_split(author, 'NCM', 'online', loader, parts=('train', 'valid'))
    artifacts = tmp_path / 'artifacts'
    valid_folder = artifacts / 'yohannes_chemistry_refit' / 'blend_inputs'
    valid_folder.mkdir(parents=True)
    meta['valid'].to_csv(valid_folder / 'NCM_online_valid.csv.gz', index=False)
    results = tmp_path / 'results'
    (results / 'selections').mkdir(parents=True)
    pd.DataFrame([{'protocol': 'fixture', 'group': 'NCM', 'our_val_rmse': 1., 'our_val_mape': 1.,
                   'validation_rows': len(meta['valid']), 'validation_cells': 1}]).to_csv(
                       results / 'selections' / 'protocol_validation.csv', index=False)
    monkeypatch.setattr(cli, 'FOLDERS', {'NCM': FOLDERS['NCM']})
    monkeypatch.setattr(cli, 'MODES', {'online': 'fixture'})
    # The shared reference checker uses its own immutable protocol label.
    from soh.yohannes import online_protocol
    monkeypatch.setitem(online_protocol.MODES, 'online', 'fixture')
    monkeypatch.setattr(cli, 'PROCESSED_RESULTS', results)
    monkeypatch.setattr(cli, 'load_author', lambda _: (author, loader))
    output = tmp_path / 'output'
    output.mkdir()
    (cli.select_all if command == 'anchor' else cli.select)(artifacts, output)
    assert (output / 'plan.json').is_file() and (output / 'validation.csv').is_file()
