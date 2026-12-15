import numpy as np
import pytest

from benchmarks.pgkan_age_residual import blend
from soh.age_residual import predict_age_residual


def test_query_predictions_are_causal_and_support_unseen_ages():
    rng = np.random.default_rng(42)
    cells = np.repeat(np.arange(6), 30)
    age = np.tile(np.arange(30), 6) / 200.
    x = np.column_stack((rng.normal(size=(len(cells), 16)), age))
    y = 1. - .1 * np.sqrt(age) + .002*x[:, 0]
    query = np.vstack([x[:8], x[-1]])
    query[-1, -1] = 4.
    complete = predict_age_residual(x, y, cells, query)
    prefix = predict_age_residual(x, y, cells, query[:8])
    np.testing.assert_array_equal(complete[:8], prefix)
    assert np.isfinite(complete).all()
    with pytest.raises(ValueError, match="Three labelled"):
        predict_age_residual(x[:60], y[:60], cells[:60], query)


def test_blend_caps_the_total_number_of_fitted_models_at_five():
    old = {"tree": .5, "lstm": .3, "ridge": .16, "kan": .04}
    assert blend(old, 0) == old
    mixed = blend(old, .2)
    assert mixed["age_spline_boost"] == .2
    assert set(mixed) == {"age_spline_boost", "tree", "lstm", "ridge"}
    assert sum(mixed.values()) == pytest.approx(1.)
    assert blend(old, 1.) == {"age_spline_boost": 1.}
