from types import SimpleNamespace

import numpy as np

from soh.peng.ensemble import component_count
from soh.peng.increment_observer import fit_increments, observe, reserve_slot


def test_query_uses_an_absolute_forecast_and_only_past_increments():
    rows = np.arange(60)
    potential = -.001 * rows
    anchor = 1. + potential
    recovered = observe(anchor, potential, rows, 8)
    np.testing.assert_allclose(recovered, anchor)
    np.testing.assert_allclose(observe(anchor, potential + .4, rows, 8), recovered)
    changed = anchor.copy()
    changed[35:] += .3
    np.testing.assert_array_equal(observe(changed, potential, rows, 8)[:35], recovered[:35])
    rows[35:] += 1
    assert observe(changed, potential, rows, 8)[35] == changed[35]


def test_unselected_source_labels_cannot_affect_increment_model():
    generator = np.random.default_rng(42)
    cells = [SimpleNamespace(rows=np.arange(60), X=generator.normal(size=(60, 3))) for _ in range(3)]
    y = generator.normal(1., .03, 180)
    idx = np.arange(0, 180, 3)
    expected = fit_increments(cells, y, idx, (.01,))[-1][.01].coef_
    changed = y.copy()
    changed[np.setdiff1d(np.arange(len(y)), idx)] = 500.
    actual = fit_increments(cells, changed, idx, (.01,))[-1][.01].coef_
    np.testing.assert_array_equal(actual, expected)
    # A different constant offset per source cell cancels from every allowed pair.
    shifted = fit_increments(cells, y + np.repeat([.6, .9, .8], 60), idx, (.01,))[-1][.01].coef_
    np.testing.assert_allclose(shifted, expected, rtol=0., atol=1e-13)


def test_ridge_fits_in_five_model_budget_including_double_heads():
    weights = reserve_slot(dict(tabm_raw=.5, raw=.2, source=.2, other=.1))
    np.testing.assert_allclose(sum(weights.values()), 1.)
    assert component_count(weights) + 1 == 5
    assert "other" not in weights
