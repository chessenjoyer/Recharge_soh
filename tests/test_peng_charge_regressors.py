import numpy as np
import pytest

from benchmarks.peng_robust_boost import FAMILIES, predict_context
from soh.peng.cell_mixup import MODES, fit_predict, pairs
from soh.peng.data import Cell


@pytest.mark.parametrize("family", FAMILIES)
def test_query_composition_does_not_change_online_forecasts(family):
    modes, fit = FAMILIES[family]
    rng = np.random.default_rng(42)
    x = rng.normal(size=(72, 4))
    y = 0.9 - .05 * x[:, 0] + .02 * x[:, 1]
    cells = np.repeat(["a", "b", "c"], 24)
    q = rng.normal(size=(12, 4))
    full = fit(x, y, cells, q)
    q[5:] += 500
    modified = fit(x, y, cells, q)
    for mode in modes:
        np.testing.assert_allclose(full[mode][:5], modified[mode][:5], rtol=0, atol=1e-12)
        assert np.isfinite(modified[mode]).all()


@pytest.mark.parametrize("family", ("shape", "within"))
def test_constant_features_return_equal_cell_mean(family):
    _, fit = FAMILIES[family]
    x = np.ones((4, 3))
    y = np.array([0.6, 0.9, 0.9, 0.9])
    predictions = fit(x, y, np.array(["a", "b", "b", "b"]), x[:2])
    for seq in predictions.values():
        np.testing.assert_allclose(seq, [0.75, 0.75])


def test_overlapping_cells_are_rejected_before_target_access():
    cell = Cell("test", None, np.ones((4, 3)), np.arange(4))
    with pytest.raises(ValueError, match="overlap"):
        predict_context([cell], [cell], None, 0, {}, None, {})


def test_mixup_partners_have_distinct_ids_and_nearby_source_labels():
    cells = np.repeat(["a", "b", "c"], 60)
    labels = np.tile(np.linspace(.8, 1., 60), 3)
    a, b, weight = pairs(labels, cells)
    assert len(a) == len(labels) and np.all(cells[a] != cells[b])
    assert np.all(abs(labels[a] - labels[b]) <= .0075)
    assert (weight < 0).any() and np.all((weight < 0) | ((weight >= .2) & (weight <= .8)))
    np.testing.assert_array_equal(b, pairs(labels, cells)[1])


def test_without_eligible_donors_mixup_reproduces_its_control():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 5))
    y = .9 + .008 * x[:, 0]
    cells = np.repeat("only", len(x))
    assert not len(pairs(y, cells)[0])
    predictions = fit_predict(x, y, cells, x[:4], MODES)
    for model in ("extra", "hist", "matern"):
        np.testing.assert_allclose(predictions[f"{model}_control"], predictions[f"{model}_mixup"])
