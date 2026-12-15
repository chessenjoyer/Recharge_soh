from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmarks.peng_online_challenge import KEY, align, ema, features, mixture, robust_mix, segments_for, smoothed
from soh.cell_similarity import CONFIGS, predict_by_similarity


def test_history_and_filter_are_causal_and_restart_at_cell_boundary():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 16))
    def cell(array):
        return SimpleNamespace(X=array, rows=np.arange(len(array)))

    np.testing.assert_allclose(features([cell(x)], "history")[:31], features([cell(x[:31])], "history"))
    ids = np.repeat(["a", "b"], 40)
    rows = np.tile(np.arange(40), 2)
    filtered = smoothed(x[:, 0], segments_for(ids, rows), 15)
    for start in (0, 40):
        prefix = x[start:start+17, 0]
        first = ema(prefix, 15)
        np.testing.assert_allclose(filtered[start:start+17], first + .5*(first-ema(first, 15)))


def test_model_budget_counts_tabm_heads_and_alignment_rejects_extra_keys():
    w = mixture({"tabm_raw":.4, "a":.35, "b":.2, "c":.05}, "new", .35)
    assert set(w) == {"tabm_raw", "a", "b", "new"}
    assert sum(w.values()) == pytest.approx(1.)
    df = pd.DataFrame({"cell":["a","a"],"original_row":[0,1],"target":[1.,.9]})
    with pytest.raises(ValueError, match="keys"):
        align(df, df.iloc[:1].set_index(KEY).index, np.ones(1))


def test_similarity_uses_only_available_prefix_and_is_independent_of_query_order():
    rng = np.random.default_rng(71)
    def cell(n):
        return SimpleNamespace(X=rng.normal(size=(n, 5)), rows=np.arange(n))

    source, first, other = [cell(12) for _ in range(4)], cell(16), cell(10)
    ids = np.arange(0, 48, 2)
    y = rng.uniform(.8, 1.0, len(ids))
    full = predict_by_similarity(source, [first, other], ids, y, CONFIGS)
    for length in (1, 4, 8, 13):
        prefix = SimpleNamespace(X=first.X[:length], rows=first.rows[:length])
        shortened = predict_by_similarity(source, [other, prefix], ids, y, CONFIGS)
        for key in CONFIGS:
            np.testing.assert_allclose(full[key][:length], shortened[key][len(other.X):], atol=1e-12)
            np.testing.assert_allclose(full[key][len(first.X):], shortened[key][:len(other.X)], atol=1e-12)


def test_disagreement_weighting_preserves_agreement_and_limits_outliers():
    data = pd.DataFrame({"a":[.9, .8], "b":[.9, .81], "c":[.9, 1.]})
    weights = {"a":.25, "b":.25, "c":.5}
    fixed = robust_mix(data, weights, 0)
    adaptive = robust_mix(data, weights, .75)
    assert adaptive[0] == pytest.approx(.9)
    assert .8 < adaptive[1] < fixed[1]
    np.testing.assert_allclose(robust_mix(data.iloc[::-1], weights, .75)[::-1], adaptive)


def test_trend_inputs_are_prefix_invariant_and_restart_per_cell():
    pytest.importorskip("torch")
    from sklearn.preprocessing import MinMaxScaler
    from soh.trend_constraint import design

    rng = np.random.default_rng(19)
    scaler = MinMaxScaler((-1, 1)).fit(rng.normal(size=(35, 4)))
    def cell(n):
        return SimpleNamespace(X=rng.normal(size=(n, 4)), rows=np.arange(n))
    first, other = cell(24), cell(10)
    full = design([first, other], scaler)
    for n in (1, 5, 8, 17):
        short = SimpleNamespace(X=first.X[:n], rows=first.rows[:n])
        partial = design([other, short], scaler)
        for original, reordered in zip(full, partial, strict=True):
            np.testing.assert_array_equal(original[:n], reordered[10:])
            np.testing.assert_array_equal(original[24:], reordered[:10])
