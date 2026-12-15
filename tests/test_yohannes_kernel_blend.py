import numpy as np
import pandas as pd
import pytest

from soh.yohannes.kernel_blend import blend, candidates, select


def test_zero_share_keeps_all_five_and_positive_shares_keep_top_four():
    base = {'a': .4, 'b': .25, 'c': .2, 'd': .1, 'e': .05}
    options = list(candidates(base))
    assert options[0] == (0., base)
    for share, weights in options[1:]:
        assert len(weights) == 5 and 'e' not in weights and weights['charge_kernel'] == share
        assert sum(weights.values()) == pytest.approx(1.)
        assert weights['a'] / weights['b'] == pytest.approx(base['a'] / base['b'])


def test_validation_selection_requires_both_metrics_and_can_keep_control():
    valid = pd.DataFrame({'target': [.8, .9, 1.], 'base': [.82, .92, 1.02]})
    best, rows = select(valid, np.array([.78, .88, .98]), {'base': 1.})
    assert best['share'] == .5 and rows[0]['weights'] == {'base': 1.}
    best, _ = select(valid, np.array([.9, 1., 1.1]), {'base': 1.})
    assert best['share'] == 0.
    np.testing.assert_array_equal(blend(valid, best['weights']), valid['base'])


def test_invalid_base_and_missing_kernel_are_rejected():
    with pytest.raises(ValueError):
        list(candidates({'a': .8}))
    with pytest.raises(ValueError):
        blend(pd.DataFrame({'a': [1.]}), {'charge_kernel': .1})
