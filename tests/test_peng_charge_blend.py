import numpy as np
import pandas as pd
import pytest

from soh.peng.charge_blend import select_weights
from soh.peng.charge_reference import CurrentEnsemble
from soh.peng.ensemble import component_count
from benchmarks.peng_cnn_blend import add_cnn, choose


def oof(errors, cell_sizes):
    rows = [(f"cell-{cell}", row) for cell, size in enumerate(cell_sizes) for row in range(size)]
    index = pd.MultiIndex.from_tuples(rows, names=["cell", "original_row"])
    return pd.DataFrame({name: .8 + value for name, value in errors.items()}, index=index).assign(target=.8)


def test_paired_networks_can_cancel_errors_and_weights_ignore_column_order():
    frame = oof({"cnn_transformer": .03, "cnn_cbam_transformer": -.02}, [7, 11, 6])
    expected = {"cnn_transformer": .4, "cnn_cbam_transformer": .6}
    assert select_weights(frame) == expected
    assert select_weights(frame.iloc[::-1, ::-1]) == expected
    assert select_weights(frame.assign(old_head=.8)) == {"old_head": 1.0}


def test_gives_each_cell_equal_weight_and_rejects_duplicate_validation_rows():
    # One 40-cycle cell favors A; each of the other two cells favors B.
    frame = oof({"a": np.r_[np.zeros(40), .1, .1],
                 "b": np.r_[np.full(40, .1), 0., 0.]}, [40, 1, 1])
    assert select_weights(frame) == {"b": 1.0}
    with pytest.raises(ValueError, match="unique validation rows"):
        select_weights(pd.concat([frame, frame.iloc[:1]]))


def test_limits_the_number_of_separate_heads_and_preserves_whole_percent():
    rng = np.random.default_rng(2026)
    frame = oof({str(i): rng.normal(0, .03, 360) for i in range(8)}, [120, 120, 120])
    selected = select_weights(frame)
    units = np.array(list(selected.values())) * 100
    assert 1 <= len(selected) <= 5 and (units > 0).all()
    np.testing.assert_allclose(units, np.round(units), atol=1e-12)
    assert round(units.sum()) == 100


def test_counts_both_tabm_heads_in_the_five_model_budget():
    # Independent columns would all enter the unconstrained optimum. Give TabM
    # lower variance so it stays after the more expensive model count is applied.
    rng = np.random.default_rng(42)
    names = ["tabm_history", "cnn_transformer", "cnn_cbam_transformer", "ridge", "catboost"]
    frame = oof({name: rng.normal(0, .01 if name == "tabm_history" else .05, 480)
                 for name in names}, [120]*4)
    selected = select_weights(frame)
    assert "tabm_history" in selected
    assert component_count(selected) <= 5 and len(selected) <= 4


def test_oversize_incumbent_cannot_be_selected_even_with_smaller_error():
    old = ["a", "b", "c", "d", "e", "f"]
    rng = np.random.default_rng(42)
    frame = oof({name: rng.normal(0, .03, 30) for name in old}, [10]*3)
    frame["cnn_transformer"] = frame["a"]
    frame["cnn_cbam_transformer"] = frame["b"]
    recipe = dict(weights={k: 1/6 for k in old}, model_count=6, postprocessing={"holt_span": 1})
    plans, audit = choose(frame, frame.target.to_numpy() + 1e-8, recipe)
    assert audit[0]["allowed"] is False
    for plan in plans.values():
        assert plan["kind"] == "blend" and component_count(plan["weights"]) <= 5


def test_archived_age_calibration_is_never_called_in_active_blends(monkeypatch):
    frame = oof({"sensor": np.linspace(-.01, .01, 30)}, [10]*3)

    def forbidden(*args, **kwargs):
        pytest.fail("The active forecast requested the archived age calibration")

    class Group:
        name = "XJTU-2C"

        def validation_frame(self, weights, extra):
            return frame

        def test_frames(self, weights, extra):
            yield 0, frame, None

    reference = CurrentEnsemble()
    reference.anchors[Group.name] = {"selected": "bias", "base": {"weights": {"sensor": 1.}, "span": 1}}
    reference.filters[Group.name] = {"params": None}
    monkeypatch.setattr("soh.peng.charge_reference._calibration", forbidden)
    active, pred, recipe = reference.validation(Group())
    assert recipe["weights"] == {"sensor": 1.} and "age_reference" not in active
    _, active_test, test_pred = next(reference.test(Group()))
    assert "age_reference" not in active_test
    np.testing.assert_array_equal(pred, frame.sensor)
    np.testing.assert_array_equal(test_pred, frame.sensor)
    with pytest.raises(ValueError, match="age_reference"):
        choose(active.assign(age_reference=.9), pred, recipe)


def test_forecast_zip_is_matched_by_source_row_and_cell(tmp_path):
    frame = oof({"a": np.array([.01, .02])}, [2])
    path = tmp_path / "fold_0.npz"
    np.savez(path, cell=["cell-0"]*2, original_row=[1, 0], target=[.8, .8],
             cnn_transformer=[.7, .9], cnn_cbam_transformer=[.6, .8])
    joined = add_cnn(frame, [path], [["cell-0"]])
    np.testing.assert_array_equal(joined.cnn_transformer, [.9, .7])
    with pytest.raises(ValueError, match="roster"):
        add_cnn(frame, [path], [["different-battery"]])


def test_stable_grid_counts_both_tabm_outputs_and_preserves_base_ratios():
    from soh.peng.stable_charge_blend import CNN, candidate_weights

    original = {"tabm_history": .40, "ridge": .30, "forest": .20, "spline": .10}
    grid = list(candidate_weights(original))
    assert grid[0] == original
    for weights in grid:
        assert component_count(weights) <= 5 and min(weights.values()) > 0
        assert sum(weights.values()) == pytest.approx(1.)
        retained = [k for k in weights if k in original]
        if retained:
            ratios = [weights[k] / original[k] for k in retained]
            np.testing.assert_allclose(ratios, ratios[0])
    equal_pair = next(w for w in grid if all(w.get(k) == .005 for k in CNN))
    assert set(equal_pair) == {"tabm_history", "ridge", *CNN}


def test_stable_one_se_ignores_single_battery_windfall_but_accepts_consistent_gain():
    from soh.peng.stable_charge_blend import prefer_stable

    weights = [{"base": 1.}, {"cnn_transformer": 1.}]
    baseline = np.ones((6, 2))
    one_outlier = baseline.copy()
    one_outlier[0] = 0.
    assert prefer_stable(np.stack([baseline, baseline]), weights) == 0
    assert prefer_stable(np.stack([baseline, one_outlier]), weights) == 0
    assert prefer_stable(np.stack([baseline, .8 * baseline]), weights) == 1


def test_meta_fold_labels_cannot_choose_the_cnn_weight_for_that_fold():
    from soh.peng.stable_charge_blend import select_stable

    frame = oof({"base": .05, "cnn_transformer": .12, "cnn_cbam_transformer": .12}, [2]*6)
    recipe = {"weights": {"base": 1.}, "postprocessing": {"holt_span": 1}}
    folds = [{"valid": [f"cell-{i}", f"cell-{i+1}"]} for i in (0, 2, 4)]
    plan, first = select_stable(frame, recipe, folds)
    assert plan["weights"] == recipe["weights"]
    perturbed = frame.copy()
    perturbed.loc[perturbed.index.get_level_values("cell").isin(folds[0]["valid"]), "target"] = 1.20
    _, second = select_stable(perturbed, recipe, folds)
    a = [row for row in first if row["fold"] == 0]
    b = [row for row in second if row["fold"] == 0]
    assert [row["cnn_share"] for row in a] == [row["cnn_share"] for row in b] == [0., 0.]
    assert b[0]["proposed_rmse"] > a[0]["proposed_rmse"]


def test_stable_selection_rejects_battery_from_another_group():
    from soh.peng.stable_charge_blend import select_stable

    frame = oof({"base": .05, "cnn_transformer": .10, "cnn_cbam_transformer": .12}, [2]*6)
    folds = [{"valid": ["cell-0", "cell-1", "other-group-cell"]},
             {"valid": ["cell-2", "cell-3"]}, {"valid": ["cell-4", "cell-5"]}]
    with pytest.raises(ValueError):
        select_stable(frame, {"weights": {"base": 1.}, "postprocessing": {"holt_span": 1}}, folds)
