from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from soh.peng.charge_partition import NAMES, PHASE_COLUMNS, design, predictions, relaxation_index
from soh.peng.data import Cell


def test_relaxation_index_recovers_exponential_time_ratio():
    time = (np.arange(10000) + .5) / 10000
    expected = np.array([.2, 1., 3., 10.])
    current = np.exp(-expected[:, None] * time)
    estimated = relaxation_index(current.mean(axis=1), current.std(axis=1))
    np.testing.assert_allclose(estimated, expected, rtol=2e-4)


def test_source_scaling_and_predictions_are_prefix_invariant(tmp_path):
    rng = np.random.default_rng(42)
    names = list(PHASE_COLUMNS)
    api = SimpleNamespace(data=SimpleNamespace(FEATURE_COLS=names), context_cap=300,
                          subsample=lambda rows, y, cap, seed: (rows[:cap], None))

    def cell(name, n, record_labels):
        x = rng.uniform(.1, 5., (n, len(names)))
        path = tmp_path / f"{name}.csv"
        if record_labels:
            pd.DataFrame({"capacity": 2 - .01*x[:, 0]}).to_csv(path, index=False)
        return Cell(name, path, x, np.arange(n))

    source = [cell("s1", 50, True), cell("s2", 53, True)]
    query = cell("missing_query_labels", 30, False)
    prefix = Cell(query.cell_id, Path("never-opened.csv"), query.X[:9].copy(), query.rows[:9])
    query.X[9:] *= 10000
    for relaxation in (False, True):
        np.testing.assert_array_equal(design(query, names, 2., relaxation)[:9],
                                      design(prefix, names, 2., relaxation))
    long = predictions(source, [query], api, 0, None, 2.)
    short = predictions(source, [prefix], api, 0, None, 2.)
    for name in NAMES:
        np.testing.assert_allclose(long[name][:9], short[name], rtol=0, atol=1e-12)
