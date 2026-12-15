import numpy as np
import pytest

from soh.peng.residual_calibration import correct, crossfit, fit_curve, select


def example():
    cells = np.repeat(np.arange(6), 12)
    forecast = np.full(len(cells), .9)
    folds = []
    for pair in ((0, 1), (2, 3), (4, 5)):
        folds.append({"source": sorted(set(cells) - set(pair)), "valid": pair})
    return forecast, forecast + .008, cells, folds


def test_curve_uses_one_vote_per_battery_and_no_target_at_inference():
    x, y, cells, _ = example()
    curve = fit_curve(x, y, cells)
    p = correct(np.array([.9, 1.03]), curve, 1.)
    np.testing.assert_allclose(p, [.9 + .008 * 6 / 11, 1.03])
    repeated = cells == 0
    weighted = fit_curve(np.r_[x, x[repeated]], np.r_[y, y[repeated]], np.r_[cells, cells[repeated]])
    assert weighted == curve
    np.testing.assert_array_equal(correct(x, curve, 0), x)
    assert correct(x[:1], curve, 1)[0] == correct(x, curve, 1)[0]


def test_heldout_targets_cannot_change_their_crossfitted_prediction():
    x, y, cells, folds = example()
    baseline = crossfit(x, y, cells, folds)
    changed = y.copy()
    changed[cells < 2] += .2
    np.testing.assert_array_equal(baseline[cells < 2], crossfit(x, changed, cells, folds)[cells < 2])
    folds[0]["source"].append(0)
    with pytest.raises(ValueError, match="Overlapping"):
        crossfit(x, y, cells, folds)


def test_conservative_selection_keeps_identity_or_learns_shared_bias():
    x, y, cells, folds = example()
    shared, candidates = select(x, y, cells, folds)
    assert shared["share"] == 1.
    assert len(candidates) == 3
    alternating = x + np.where(cells % 2, .008, -.008)
    identity, _ = select(x, alternating, cells, folds)
    assert identity["share"] == 0.
    perfect, _ = select(x, x, cells, folds)
    assert perfect == {"share": 0., "curve": None}
