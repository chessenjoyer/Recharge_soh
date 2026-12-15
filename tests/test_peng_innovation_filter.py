import numpy as np
import pytest

from soh.peng.innovation_filter import IDENTITY, apply, innovations


def test_linear_degradation_is_preserved_including_warmup():
    rows = np.arange(93)
    forecast = 1. - .0003 * rows
    members = np.column_stack((forecast * .99, forecast * 1.01))
    for gate in ("disagreement", "uniform"):
        result = apply(forecast, members, [.5, .5], np.repeat("A", len(rows)), rows,
                       dict(block=12, strength=1., gate=gate))
        np.testing.assert_allclose(result, forecast, atol=1e-14)


def test_prefix_and_cell_gap_resets_are_independent():
    rng = np.random.default_rng(42)
    members = rng.normal(1., .01, (80, 2))
    weights = np.array([.6, .4])
    forecast = members @ weights
    cells = np.repeat(["a", "b"], 40)
    rows = np.tile(np.r_[np.arange(20), np.arange(22,42)], 2)
    plan = dict(block=12, strength=.5, gate="disagreement")
    total = apply(forecast, members, weights, cells, rows, plan)
    for start, end in [(0, 17), (20, 33), (40, 55), (60, 80)]:
        sl = slice(start, end)
        alone = apply(forecast[sl], members[sl], weights, cells[sl], rows[sl], plan)
        np.testing.assert_array_equal(alone, total[sl])
    np.testing.assert_array_equal(apply(forecast, members, weights, cells, rows, IDENTITY), forecast)


def test_agreement_preserves_common_jump_and_disagreement_reduces_it():
    members = np.ones((30, 2))
    cells, rows, weights = np.repeat("A", 30), np.arange(30), [.5,.5]
    plan = dict(block=4, gate="disagreement", strength=1.)
    members[-1] = [1.01, 1.02]
    baseline = members.mean(axis=1)
    assert apply(baseline, members, weights, cells, rows, plan)[-1] == baseline[-1]
    members[-1] = [1.02, .99]
    baseline = members.mean(axis=1)
    gated = apply(baseline, members, weights, cells, rows, plan)
    assert 1. < gated[-1] < baseline[-1]
    with pytest.raises(ValueError, match="convex"):
        innovations(baseline, members, [1., 1.], cells, rows, 4)
