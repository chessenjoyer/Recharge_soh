import numpy as np
import pytest

from benchmarks.peng_damage_filter import check_anchor_plans
from soh.peng.damage_filter import apply, gain_matched_ema, states


def test_relaxing_filter_has_nonincreasing_level_and_resets_per_segment():
    p = np.array([.99,.96,.93,.97,.94,.92,1.01,1.04,1.06])
    rows = np.array([0,1,2,3,7,8,1,2,3])
    segments = [slice(0,6), slice(6,9)]
    params = dict(damage=.25, gain=.35, retention=.5)
    level, temporary = states(p, rows, segments, **params)
    for window in (slice(0,4), slice(4,6), slice(6,9)):
        assert level[window.start] == p[window.start]
        assert temporary[window.start] == 0.
        assert (np.diff(level[window]) <= 0).all()
    assert temporary.min() < 0 < temporary.max()
    np.testing.assert_array_equal(apply(p, rows, segments, None), p)
    np.testing.assert_allclose(apply(p[:3], rows[:3], [slice(0,3)], params), (level+temporary)[:3])


def test_relaxing_filter_splits_signed_innovations_and_retains_rebound():
    signal = np.array([1., .8, 1.05, .95])
    rows = np.arange(len(signal))
    segments = [slice(0, len(signal))]
    params = dict(damage=.25, gain=.5, retention=.5)
    level, temporary = states(signal, rows, segments, **params)
    np.testing.assert_allclose(level, [1., .95, .95, .94609375])
    np.testing.assert_allclose(temporary, [0., -.075, .03125, .009765625])
    np.testing.assert_allclose(apply(signal, rows, segments, params), [1., .875, .98125, .955859375])


def test_controls_use_the_same_resets_and_unlock_only_the_level_sign():
    signal = np.array([1., .8, 1.05, .95, .75, .85, .9, .8])
    rows = np.array([0, 1, 2, 3, 5, 6, 0, 1])
    segments = [slice(0, 6), slice(6, 8)]
    params = dict(damage=.25, gain=.5, retention=.5)
    constrained, _ = states(signal, rows, segments, **params)
    free, deviation = states(signal, rows, segments, **params, monotone=False)
    np.testing.assert_allclose(free[:3], [1., .95, .984375])
    assert constrained[2] == constrained[1] and free[2] > free[1]
    np.testing.assert_allclose(free[[0,4,6]], signal[[0,4,6]])
    np.testing.assert_array_equal(deviation[[0,4,6]], [0., 0., 0.])
    np.testing.assert_allclose(gain_matched_ema(signal, rows, segments, params),
                               [1., .9, .975, .9625, .75, .8, .9, .85])
    np.testing.assert_array_equal(gain_matched_ema(signal, rows, segments, None), signal)


def test_unsupported_refinement_anchor_reports_group_and_method():
    plans = {f"group_{i}": {"selected": "holt"} for i in range(11)}
    check_anchor_plans(plans)
    plans["group_3"] = {"selected": "unimplemented_method"}
    with pytest.raises(ValueError, match="group_3.*unimplemented_method"):
        check_anchor_plans(plans)
