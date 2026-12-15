import pytest

from soh.yohannes.chemistry_models import scores


def test_one_prediction_per_cycle_for_vector_and_column_outputs():
    assert scores([.6, .9], [[.6], [.9]]) == {"rmse_pp": 0., "mape_pct": 0., "mae_pp": 0.}
    with pytest.raises(ValueError, match="aligned"):
        scores([.6, .9], [[.6, .9], [.6, .9]])
    with pytest.raises(ValueError, match="finite"):
        scores([.6, float("nan")], [.6, .9])
