"""Evaluate saved SoH predictions without training or changing the test split."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def metrics(target, prediction):
    target, prediction = np.asarray(target, float), np.asarray(prediction, float)
    if target.size == 0 or target.shape != prediction.shape:
        raise ValueError('Empty or misaligned predictions')
    if not np.isfinite(target).all() or not np.isfinite(prediction).all() or np.any(target <= 0):
        raise ValueError('Finite predictions and positive SoH targets required')
    error = prediction - target
    return {
        'mae_pp': float(np.mean(np.abs(error))),
        'mape_pct': float(np.mean(np.abs(error / target)) * 100),
        'rmse_pp': float(np.sqrt(np.mean(error**2))),
        'n': int(target.size),
    }


def battery_metrics(frame, target_pct, prediction_pct):
    """Report errors with equal weight per cycle and equal weight per battery."""
    target_pct = np.asarray(target_pct)
    prediction_pct = np.asarray(prediction_pct)
    pooled = metrics(target_pct, prediction_pct)
    if len(frame) != target_pct.size:
        raise ValueError('Expected one SoH value per row')
    per_battery = {
        battery: metrics(target_pct[rows], prediction_pct[rows])
        for battery, rows in frame.groupby('battery_id').indices.items()
    }
    macro = {
        key: float(np.mean([row[key] for row in per_battery.values()]))
        for key in ('mae_pp', 'mape_pct', 'rmse_pp')
    }
    return {'pooled': pooled, 'per_battery': per_battery, 'macro_battery': macro}


def main():
    source = Path('artifacts/article_prototypes/soh/test_predictions.csv')
    frame = pd.read_csv(source)
    results = {}
    for name, group in frame.groupby('model', sort=False):
        scores = battery_metrics(group, group.target_soh_pct.to_numpy(), group.predicted_soh_pct.to_numpy())
        scores['per_battery'] = {str(k): v for k, v in scores['per_battery'].items()}
        results[name] = scores
    report = {
        'source': str(source),
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'retrained': False,
        'units': 'Input SoH in percent; MAE/RMSE in percentage points; MAPE in percent',
        'aggregation': 'pooled weights every test row equally; macro weights batteries equally',
        'models': results,
    }
    output = source.with_name('additional_metrics.json')
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
