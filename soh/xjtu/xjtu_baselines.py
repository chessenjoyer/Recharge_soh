"""Evaluate cycle-life regressors on the original BatteryLife XJTU split."""

import argparse
import ast
import hashlib
import importlib
import json
import pickle
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from soh.constants import (
    XJTU_BASELINES_ARCHIVES as ARCHIVES,
    XJTU_BASELINES_MAX_PREFIX as MAX_PREFIX,
    XJTU_BASELINES_OUT as OUT,
    XJTU_BASELINES_PREFIXES as PREFIXES,
    XJTU_BASELINES_RAW as RAW,
    XJTU_BASELINES_SPLITS as SPLITS,
)


class CurveUnpickler(pickle.Unpickler):
    """Read verified BatteryLife dictionaries without importing arbitrary globals."""

    def find_class(self, module, name):
        if module == 'numpy' and name in {'ndarray', 'dtype'}:
            return getattr(np, name)
        if module in {'numpy.core.multiarray', 'numpy._core.multiarray'}:
            if name in {'_reconstruct', 'scalar'}:
                return getattr(importlib.import_module(module), name)
        if module in {'numpy.core.numeric', 'numpy._core.numeric'} and name == '_frombuffer':
            return getattr(importlib.import_module(module), name)
        raise pickle.UnpicklingError(f'Unexpected global in official archive: {module}.{name}')


def archive_checksums():
    for filename, expected in ARCHIVES.items():
        path = RAW / filename
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'md5').hexdigest()
        if actual != expected:
            raise ValueError(f'{filename}: expected Zenodo v4 MD5 {expected}, got {actual}')


def read_official_splits():
    script = ast.parse((RAW / 'data_split_recorder.py').read_text(encoding='utf-8-sig'))
    recorder = next(node for node in script.body if isinstance(node, ast.ClassDef) and node.name == 'split_recorder')
    variable_names = {f'XJTU_{part}_files': part for part in SPLITS}
    groups = {}
    for node in recorder.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in variable_names:
                groups[variable_names[name]] = ast.literal_eval(node.value)
    ids = [name for part in SPLITS for name in groups[part]]
    if [len(groups[part]) for part in SPLITS] != [15, 4, 4] or len(set(ids)) != 23:
        raise ValueError('Expected the original, disjoint XJTU 15/4/4 split')
    return groups


def cycle_curve(cycle, nominal):
    columns = ('voltage_in_V', 'current_in_A', 'charge_capacity_in_Ah', 'discharge_capacity_in_Ah', 'time_in_s')
    frame = pd.DataFrame({name: cycle[name] for name in columns}, dtype=np.float64)
    frame.loc[(frame.iloc[:, 2:4] < 0).any(axis=1)] = np.nan
    voltage, current, charge, discharge, _ = frame.bfill().to_numpy().T
    current = current / nominal
    cutoff = np.flatnonzero(current >= .01)[-1]
    active = np.abs(current[cutoff:]) > .01

    def resample(*values):
        n = len(values[0])
        if n == 0:
            raise ValueError('BatteryLife phase slice contains no samples')
        return np.stack([np.interp(np.linspace(1, n + 1, 150), np.arange(1, n + 1), x) for x in values])

    charge_curve = resample(voltage[:cutoff], current[:cutoff], charge[:cutoff] / nominal)
    discharge_curve = resample(voltage[cutoff:][active], current[cutoff:][active], discharge[cutoff:][active] / nominal)
    curve = np.concatenate((charge_curve, discharge_curve), axis=1)
    curve[0] /= curve[0].max()
    return curve


def prepare_curves():
    archive_checksums()
    groups = read_official_splits()
    with ZipFile(RAW / 'Life labels.zip') as label_archive:
        member, = [path for path in label_archive.namelist() if Path(path).name == 'XJTU_labels.json']
        labels = json.loads(label_archive.read(member))
    curves, cell_ids, life, split = [], [], [], []
    with ZipFile(RAW / 'XJTU.zip') as curve_archive:
        pkl_paths = [path for path in curve_archive.namelist() if path.endswith('.pkl') and Path(path).name.startswith('XJTU_')]
        members = {Path(path).name: path for path in pkl_paths}
        if len(pkl_paths) != len(members):
            raise ValueError('Duplicated cell file in the dataset archive')
        for part in SPLITS:
            for cell in groups[part]:
                with curve_archive.open(members[cell]) as stream:
                    battery = CurveUnpickler(stream).load()
                nominal = float(battery['nominal_capacity_in_Ah'])
                prefix = battery['cycle_data'][:MAX_PREFIX]
                label = float(labels[cell])
                if len(prefix) != MAX_PREFIX or not label > MAX_PREFIX or nominal != 2.0:
                    raise ValueError(f'{cell}: insufficient early cycles or inconsistent capacity/life label')
                sample = np.stack([cycle_curve(c, nominal) for c in prefix]).astype(np.float32)
                if sample.shape != (100, 3, 300) or not np.isfinite(sample).all():
                    raise ValueError(f'{cell}: invalid cycle curve tensor')
                curves.append(sample)
                cell_ids.append(cell)
                life.append(label)
                split.append(part)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / 'curves.npz', curves=np.stack(curves), cell_ids=cell_ids, labels=life, splits=split)


def prefix_features(curves):
    """Prefix-level features from phase landmarks and observed capacity changes."""
    landmarks = np.linspace(0, 149, 8, dtype=int)
    cycle = curves[..., np.r_[landmarks, landmarks + 150]].reshape(*curves.shape[:2], -1)
    q_end = curves[:, :, 2, [149, 299]]
    features = []
    for count in range(1, MAX_PREFIX + 1):
        history = cycle[:, :count]
        q = q_end[:, :count]
        change = q[:, -1] - q[:, 0]
        features.append(np.column_stack((
            np.full(len(curves), count / MAX_PREFIX),
            history.mean(axis=1),
            q[:, 0], q[:, -1], change, change / max(count - 1, 1), q.std(axis=1),
        )))
    return np.stack(features, axis=1)


def metrics(y, yhat):
    absolute = np.abs(y - yhat)
    relative = absolute / y
    return {
        'mae_cycles': float(absolute.mean()), 'rmse_cycles': float(np.sqrt((absolute**2).mean())),
        'mape_percent': float(100 * relative.mean()), 'acc_at_15_percent': float(100 * (relative <= .15).mean()),
        'observations': int(y.size),
    }


def run_baselines(curves, labels, cell_ids, splits):
    features = prefix_features(curves)
    prefix_count = np.tile(np.arange(1, MAX_PREFIX + 1), len(labels))
    x = features.reshape(len(prefix_count), -1)
    y = np.repeat(labels, MAX_PREFIX)
    groups = np.repeat(splits, MAX_PREFIX)
    train, val, test = (groups == part for part in SPLITS)
    score_rows, prediction_rows, grid_rows = [], [], []
    models = {'Dummy mean': (np.full(val.sum(), y[train].mean()), np.full(test.sum(), y[train].mean()))}
    grids = {
        'Ridge': [(alpha, make_pipeline(StandardScaler(), Ridge(alpha=alpha))) for alpha in (0.1, 1, 10, 100)],
        'CatBoost': [((depth, iterations), CatBoostRegressor(depth=depth, iterations=iterations,
                     learning_rate=0.05, thread_count=2, random_seed=42, verbose=False, allow_writing_files=False))
                     for depth in (2, 4) for iterations in (150, 350)],
    }
    chosen = {}
    for name, candidates in grids.items():
        ranked = []
        for hyperparams, model in candidates:
            model.fit(x[train], y[train])
            value = model.predict(x[val])
            val_metrics = metrics(y[val], value)
            ranked.append((val_metrics['mape_percent'], hyperparams, model, value))
            grid_rows.append({'model': name, 'hyperparameters': json.dumps(hyperparams), **val_metrics})
        validation_mape, hyperparams, winner, val_pred = min(ranked, key=lambda item: item[0])
        chosen[name] = {'hyperparameters': hyperparams, 'validation_mape_percent': validation_mape}
        models[name] = (val_pred, winner.predict(x[test]))
    repeated_cells = np.repeat(cell_ids, MAX_PREFIX)
    for name, (val_pred, test_pred) in models.items():
        for part, mask, pred in [('val', val, val_pred), ('test', test, test_pred)]:
            actual = y[mask]
            count = prefix_count[mask]
            cells = repeated_cells[mask]
            for prefix in ('all', *PREFIXES):
                keep = np.ones(len(count), dtype=bool) if prefix == 'all' else count == prefix
                score_rows.append({'model': name, 'split': part, 'prefix': prefix,
                                   'n_cells': len(set(cells[keep])), **metrics(actual[keep], pred[keep])})
            prediction_rows.extend({'model': name, 'split': part, 'cell_id': cell, 'prefix': p,
                                    'life_cycles': target, 'prediction_cycles': estimate}
                                   for cell, p, target, estimate in zip(cells, count, actual, pred))
    pd.DataFrame(score_rows).to_csv(OUT / 'metrics.csv', index=False)
    pd.DataFrame(prediction_rows).to_csv(OUT / 'predictions.csv', index=False)
    pd.DataFrame(grid_rows).to_csv(OUT / 'validation_grid.csv', index=False)
    protocol = {
        'dataset': 'BatteryLife v4 XJTU only, official original cell split',
        'source': 'https://zenodo.org/records/14969822', 'archive_md5': ARCHIVES,
        'split_sha256': hashlib.sha256((RAW / 'data_split_recorder.py').read_bytes()).hexdigest(),
        'curve_shape': list(curves.shape), 'prefixes_fit': 'every integer 1 through 100 on each training cell',
        'target': 'published total life in cycles, rather than remaining cycles after prefix',
        'selection': 'lowest pooled MAPE across 100 prefixes on the four validation cells',
        'feature_summary': 'prefix count, averages of eight U/I/Q landmarks in each phase, initial and latest capacity, capacity change/slope/std',
        'model_selection': chosen,
        'cell_ids': {part: cell_ids[splits == part].tolist() for part in SPLITS},
        'cell_lives': dict(zip(cell_ids, labels)), 'catboost_seed': 42,
    }
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    print(pd.DataFrame(score_rows).query("split == 'test'").to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='Create the standardized curve cache and exit')
    parser.add_argument('--use-cache', action='store_true', help='Reuse the locally verified curve cache')
    args = parser.parse_args()
    if not args.use_cache:
        prepare_curves()
    if not args.prepare_only:
        with np.load(OUT / 'curves.npz', allow_pickle=False) as data:
            run_baselines(data['curves'], data['labels'], data['cell_ids'], data['splits'])


if __name__ == "__main__":
    main()
