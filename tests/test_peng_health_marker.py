from pathlib import Path

import numpy as np

from soh.peng.data import Cell
from soh.peng.health_marker import choose_marker, features, fit_curve


def test_transfer_selects_shared_decreasing_sensor_with_limited_extrapolation():
    rng = np.random.default_rng(42)
    ids = np.repeat(["a", "b", "c", "d"], 40)
    age = np.tile(np.linspace(0, 1, 40), 4)
    y = 1. - .2 * age
    x = np.column_stack((age, rng.normal(size=len(ids))))
    marker, curve, _ = choose_marker(x, y, ids)
    assert marker == 0 and curve.sign == -1
    pred = curve.predict(np.array([-10., -.5, .5, 1.5, 10.]))
    assert (np.diff(pred) <= 0).all()
    assert pred.max() <= y.max() + .02 and pred.min() >= y.min() - .02


def test_constant_indicator_gives_equal_weight_to_cells():
    curve = fit_curve(np.ones(7), np.array([.5, 1, 1, 1, 1, 1, 1]), np.array(["a"] + ["b"]*6))
    np.testing.assert_allclose(curve.predict([-100., 1., 100.]), .75)


def test_marker_features_for_first_observations_do_not_use_later_charges():
    x = np.random.default_rng(234).normal(size=(30, 16))
    short = Cell("test", Path("unused"), x[:3], np.arange(3))
    full = Cell("test", Path("unused"), x, np.arange(30))
    np.testing.assert_array_equal(features(short), features(full)[:3])
