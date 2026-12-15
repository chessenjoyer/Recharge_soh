import numpy as np
import pandas as pd

from soh.peng.conditional_blend import CONTROL, apply, forecasts, gate


def test_gate_is_bounded_and_complementary():
    raw = np.array([0.75, 0.90, 1.05])
    np.testing.assert_allclose(gate(raw, "above"), [0., .5, 1.])
    np.testing.assert_allclose(gate(raw, "below") + gate(raw, "above"), 1.)


def test_conditional_prediction_is_causal_and_target_free():
    index = pd.MultiIndex.from_product([["c"], range(20)], names=["cell", "original_row"])
    x = pd.DataFrame({"first": np.linspace(1., .8, 20), "second": np.linspace(.92, .85, 20)}, index=index)
    recipe = {"weights": {"first": .7, "second": .3}, "postprocessing": {"holt_span": 4}}
    options = dict(share=.5, expert="median", region="below")
    current, experts = forecasts(x, recipe)
    early, first = forecasts(x.iloc[:8], recipe)
    np.testing.assert_allclose(apply(current, experts, options)[:8], apply(early, first, options))
    np.testing.assert_array_equal(apply(current, experts, CONTROL), current)
