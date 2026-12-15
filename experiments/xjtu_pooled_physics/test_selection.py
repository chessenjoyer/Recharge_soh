import numpy as np
import pandas as pd

from experiments.xjtu_pooled_physics.blend import best_weights, heads, predict


def test_complementary_predictions_recover_percent_weights():
    y = np.linspace(.7, 1., 40)
    frame = pd.DataFrame({"target": y, "a": y-.01, "b": y+.03})
    w = best_weights(frame, ["a", "b"], [.01, .01])
    assert w == {"a": .75, "b": .25}
    np.testing.assert_allclose(predict(frame, w), y)


def test_shared_filter_dependency_is_counted_once():
    assert heads({"filter_physics"}) == 2
    assert heads({"filter_recovery", "filter_physics", "filter_catboost", "tabpfn"}) == 4
    assert heads({"neural_exposure", "exposure_damage"}) == 2
