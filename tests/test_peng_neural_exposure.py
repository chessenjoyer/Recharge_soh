from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.peng import exposure, neural_exposure as neural
from soh.peng.data import Cell


def test_monotone_neural_damage_and_zero_transient_at_equilibrium(tmp_path):
    rng = np.random.default_rng(42)
    sensors = rng.normal(size=(90, 16))
    with threadpool_limits(1):
        regimes = exposure.fit_regimes(sensors, 3)
    cell = Cell("test", tmp_path/"no_labels.csv", sensors, np.arange(len(sensors)))
    x, fp = neural.tensors(neural.fingerprint_design([cell], regimes))
    coefficients = np.ones(x.shape[1])*.1
    with torch.random.fork_rng(devices=[]):
        model = neural.DamageNet(coefficients, 16)
        for par in model.parameters():
            torch.nn.init.uniform_(par, -.4, .4)
    damage, _ = model.parts(x, fp)
    assert damage[0] == 0 and torch.all(torch.diff(damage) >= -1e-7)
    x[:, model.n_level:-exposure.REGIMES] = 0.
    _, transient = model.parts(x, fp)
    torch.testing.assert_close(transient, torch.zeros_like(transient), rtol=0, atol=1e-7)


def test_inner_regimes_exclude_stop_cells_and_predictions_are_prefix_invariant(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    source = []
    for i in range(5):
        x = rng.normal(size=(40, 16))
        p = tmp_path/f"{i}.csv"
        pd.DataFrame({"capacity": 2 - np.arange(40)*.003 + x[:,0]*.02}).to_csv(p, index=False)
        source.append(Cell(str(i), p, x, np.arange(40)))
    query = Cell("query", tmp_path/"no_labels.csv", rng.normal(size=(30,16)), np.arange(30))
    sample = np.arange(0, 200, 2)
    api = SimpleNamespace(context_cap=100, subsample=lambda rows,*args:(sample,None))
    seen = []
    original = exposure.fit_regimes
    def trace(x, seed):
        seen.append(x.copy())
        return original(x, seed)
    monkeypatch.setattr(exposure, "fit_regimes", trace)
    args = source, [query], api, 4, None, 2., [neural.NAME]
    with threadpool_limits(1):
        before = neural.predictions(*args)[neural.NAME]
        query.X[12:] = 1.e6
        after = neural.predictions(*args)[neural.NAME]
    heldout = np.random.default_rng(4).permutation(list("01234"))[0]
    np.testing.assert_array_equal(seen[0], np.concatenate([c.X[::2] for c in source if c.cell_id != heldout]))
    np.testing.assert_array_equal(seen[1], np.concatenate([c.X[::2] for c in source]))
    np.testing.assert_allclose(before[:12], after[:12], rtol=0, atol=1e-7)
