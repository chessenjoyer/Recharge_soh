import numpy as np
import pandas as pd

from benchmarks.peng_candidates import MODEL, select


def test_battery_validation_keeps_ties_and_counts_tabm_heads():
    index = pd.MultiIndex.from_product([["a", "b"], range(6)], names=["cell", "original_row"])
    truth = np.linspace(.75, .98, len(index))
    weights = {"tabm_raw": .45, "ridge": .3, "gru": .2, "kan": .05}
    base = {"weights": weights, "span": 1}
    frame = pd.DataFrame({name: truth + .02 for name in weights}, index=index)
    frame["target"] = truth
    frame[MODEL] = truth + .05
    selected, _ = select(frame, base)
    assert selected == base
    frame[MODEL] = truth - .02
    selected, grid = select(frame, base)
    assert len(grid) == 101
    assert selected["weights"][MODEL] == .5
    assert "kan" not in selected["weights"]
    assert np.isclose(sum(selected["weights"].values()), 1.)
    assert sum(2 if k.startswith("tabm_") else 1 for k in selected["weights"]) <= 5



def test_reference_features_match_every_prefix_and_ignore_future_cycles():
    from soh.peng.data import early_reference_delta

    x = np.random.default_rng(42).normal(size=(19, 16))
    full = early_reference_delta(x)
    np.testing.assert_array_equal(full[0], np.zeros(16))
    for stop in range(1, len(x) + 1):
        np.testing.assert_array_equal(full[:stop], early_reference_delta(x[:stop]))
        np.testing.assert_allclose(full[stop-1], x[stop-1] - np.median(x[:min(5, stop)], axis=0))
