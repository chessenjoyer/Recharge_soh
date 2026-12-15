from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from soh.peng import exposure
from soh.peng.data import Cell


def test_fitted_damage_is_nondecreasing_and_exposure_restarts_each_cell(tmp_path):
    rng = np.random.default_rng(42)
    data = rng.normal(size=(130, 16))
    scaler = StandardScaler().fit(data)
    centers = scaler.transform(data[:exposure.REGIMES])
    c = Cell("test", tmp_path/"no_capacity.csv", data, np.arange(len(data)))
    x = exposure.design(c, scaler, centers, 2.)
    y = 1 - np.arange(len(x))/200 + .02*np.sin(np.arange(len(x)))
    coef = exposure.fit_coefficients(x, y, np.zeros(len(x)))
    rates = coef[-exposure.REGIMES:]
    assert np.all(rates >= 0)
    dose = -x[:, -exposure.REGIMES:]
    np.testing.assert_allclose(dose.sum(axis=1), np.arange(len(x))/200.)
    assert np.all(np.diff(dose @ rates) >= -1e-12)
    repeated = Cell("constant", c.path, np.tile(data[15], (40, 1)), np.arange(40))
    constant = exposure.design(repeated, scaler, centers, 2.)
    # Both transient feature blocks vanish when the instantaneous sensor equals its slow mean.
    np.testing.assert_allclose(constant[:, 1+16+exposure.REGIMES:-exposure.REGIMES], 0, atol=1e-12)
    np.testing.assert_allclose(constant[0, -exposure.REGIMES:], 0)


def test_query_without_capacity_and_arbitrary_future_rows(tmp_path):
    rng = np.random.default_rng(2)
    source = []
    for i in range(4):
        x = rng.normal(size=(40, 16))
        p = tmp_path/f"{i}.csv"
        pd.DataFrame({"capacity": 2 - np.arange(len(x))*.002 + x[:,0]*.02}).to_csv(p, index=False)
        source.append(Cell(str(i), p, x, np.arange(len(x))))
    q = Cell("test", tmp_path/"missing.csv", rng.normal(size=(30,16)), np.arange(30))
    api = SimpleNamespace(context_cap=100, subsample=lambda rows,*args:(rows[:100],None))
    args = source, [q], api, 4, None, 2., [exposure.NAME]
    before = exposure.predictions(*args)[exposure.NAME]
    q.X[15:] = -1.e6
    after = exposure.predictions(*args)[exposure.NAME]
    np.testing.assert_allclose(before[:15], after[:15], rtol=0, atol=1e-12)
