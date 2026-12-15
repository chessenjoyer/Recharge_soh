import numpy as np

from benchmarks.peng_online_ablation import ablation, weight_grid
from soh.peng.history import track_model_changes


def test_removing_pls_preserves_the_other_components_relative_weights():
    prior = {"weights": {"local_pls8": 0.2, "tree": 0.5, "ridge": 0.3}}
    original = {"weights": {"tree": 1.0}}
    arms = ablation(prior, original)
    for span in (1, 8):
        without = arms[f"without_pls_span{span}"]
        assert without["span"] == span
        assert without["weights"].keys() == {"tree", "ridge"}
        np.testing.assert_allclose(list(without["weights"].values()), [0.625, 0.375])
        assert arms[f"with_pls_span{span}"]["weights"] == prior["weights"]


def test_every_candidate_blend_counts_tabm_as_two_heads():
    names = ["tree", "tabm_raw", "ridge", "net", "kernel", "tabm_history"]
    anchor = dict(tree=.4, ridge=.3, net=.2, tabm_raw=.1)
    weights = weight_grid(names, [anchor])
    assert (weights >= 0).all()
    np.testing.assert_allclose(weights.sum(axis=1), 1.)
    assert ((weights > 0) @ np.array([1, 2, 1, 1, 1, 2]) <= 5).all()


def test_track_model_changes_uses_only_prefix_and_resets_at_gaps_and_new_cells():
    anchor = np.array([.92, .91, .88, .84, .83, .97, .95])
    physical = np.array([.89, .87, .86, .81, .82, .92, .89])
    rows = np.array([1, 2, 3, 7, 8, 1, 2])
    segments = [slice(0, 5), slice(5, 7)]
    result = track_model_changes(anchor, physical, rows, segments, span=3)
    expected = []
    for i, current in enumerate(anchor):
        if i in (0, 3, 5):
            estimate = current
        else:
            estimate += physical[i] - physical[i - 1]
            estimate += .5 * (current - estimate)
        expected.append(estimate)
    np.testing.assert_allclose(result, expected)
    prefix = track_model_changes(anchor[:4], physical[:4], rows[:4], [slice(0, 4)], span=3)
    np.testing.assert_allclose(prefix, result[:4])
