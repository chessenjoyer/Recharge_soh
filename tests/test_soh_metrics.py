import pandas as pd
import pytest

from recharge_baseline.soh_metrics import battery_metrics, metrics


def test_soh_metric_units():
    result = metrics([100, 50], [90, 55])
    assert result['mae_pp'] == pytest.approx(7.5)
    assert result['mape_pct'] == pytest.approx(10)
    assert result['rmse_pp'] == pytest.approx(62.5 ** .5)


def test_zero_target_rejected():
    with pytest.raises(ValueError):
        metrics([0], [1])


def test_cycle_and_battery_averages_use_different_weights():
    frame = pd.DataFrame({'battery_id': ['a', 'b', 'a', 'a']}, index=[10, 12, 14, 17])
    scores = battery_metrics(frame, [90, 90, 90, 90], [90, 82, 90, 90])
    assert scores['per_battery']['a']['n'] == 3
    assert scores['per_battery']['b']['mae_pp'] == 8
    assert scores['pooled']['mae_pp'] == 2
    assert scores['macro_battery']['mae_pp'] == 4


def test_battery_metrics_reject_missing_cycle():
    frame = pd.DataFrame({'battery_id': ['a', 'b']})
    with pytest.raises(ValueError, match='one SoH value per row'):
        battery_metrics(frame, [90], [90])
