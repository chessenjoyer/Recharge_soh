import numpy as np
import pandas as pd

from soh.liu.pikan_validation_upgrade import shrink_weights, soft_age_scale, stable_gain, within_cell_split


def test_soft_age_stays_ordered_beyond_training_and_is_prefix_invariant():
    train = np.column_stack([np.ones(100), np.arange(100)]).astype(np.float32)
    test = np.array([[np.nan, 100], [1, 150], [1, 1000]], dtype=np.float32)
    _, transformed = soft_age_scale(train, test)
    assert np.isfinite(transformed).all()
    assert (np.diff(transformed[:, -1]) > 0).all()
    assert (np.abs(transformed) <= 1).all()
    np.testing.assert_array_equal(transformed[:2], soft_age_scale(train, test[:2])[1])


def test_blocked_validation_purges_adjacent_pair_endpoints():
    frame = pd.DataFrame(dict(cell=np.repeat(["a", "b"], 50), cycle=np.tile(np.arange(50), 2),
                              target=.9, observable=True))
    for mode in ("blocked_suffix", "random_pairs"):
        a, b = within_cell_split(frame, mode)
        assert np.array_equal(frame.cell.to_numpy()[a], frame.cell.to_numpy()[a + 1])
        assert np.array_equal(frame.cell.to_numpy()[b], frame.cell.to_numpy()[b + 1])
        overlap = np.intersect1d(np.r_[a, a + 1], np.r_[b, b + 1])
        assert bool(overlap.size) == (mode == "random_pairs")


def test_guard_uses_paired_validation_battery_errors():
    frame = pd.DataFrame(dict(cell=np.repeat(["a", "b", "c"], 4), target=.9))
    predictions = {"old": np.full(12, .93), "better": np.full(12, .91), "worse": np.full(12, .95)}
    baseline = dict(weights_pct={"old": 100}, validation_rmse=3, validation_mape=3 / .9)
    assert stable_gain(frame, predictions, baseline, {"weights_pct": {"better": 100}}) < 0
    assert stable_gain(frame, predictions, baseline, {"weights_pct": {"worse": 100}}) > 0
    mix = shrink_weights({"old": 70, "better": 30}, {"old": 95, "worse": 5}, .25)
    assert set(mix) == {"old", "better", "worse"}
    assert sum(mix.values()) == 100
