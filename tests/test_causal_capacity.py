from pathlib import Path

import numpy as np

from soh.causal_capacity import CANDIDATES, charge_views, fit_candidate
from soh.peng.data import Cell, source_bounds


def test_charge_views_are_prefix_invariant_and_reset_between_batteries():
    rng = np.random.default_rng(19)
    cells = [Cell(str(i), Path(), rng.normal(size=(35, 16)), np.arange(35)) for i in range(2)]
    bounds = source_bounds(cells[:1])
    full = charge_views(cells, *bounds)
    for length in (1, 4, 8, 17, 34):
        second = cells[1]
        prefix = Cell(second.cell_id, second.path, second.X[:length], second.rows[:length])
        partial = charge_views([prefix], *bounds)
        for view, width in (("raw", 17), ("trend", 65)):
            assert partial[view].shape == (length, width)
            np.testing.assert_array_equal(full[view][35:35 + length], partial[view])


def test_rbf_physics_penalty_discourages_growth_on_observed_training_pairs():
    rng = np.random.default_rng(13)
    rows = np.tile(np.arange(45), 3)
    cells = np.repeat(["a", "b", "c"], 45)
    x = rng.normal(size=(len(rows), 10))
    y = 1 - 0.001 * rows + 0.03 * x[:, 0]
    order = rng.permutation(len(rows))
    growth = {}
    for candidate in CANDIDATES:
        if candidate.name not in {"rbf_trend", "pi_rbf_trend"}:
            continue
        fitted = fit_candidate(candidate, x[order], y[order], cells[order], rows[order], seed=0)
        estimates = fitted.predict(x).reshape(3, 45)
        growth[candidate.name] = np.square(np.maximum(np.diff(estimates, axis=1), 0)).sum()
    assert growth["pi_rbf_trend"] < growth["rbf_trend"]
