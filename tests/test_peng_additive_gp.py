from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from soh.peng import additive_gp, physical_gp
from soh.peng.data import Cell


@pytest.mark.parametrize("model", [additive_gp, physical_gp])
def test_additive_gp_uses_only_sampled_training_labels_and_query_prefix(tmp_path, model):
    rng = np.random.default_rng(42)
    cells = []
    for name in ("a", "b", "c"):
        x = rng.normal(size=(20, 16))
        path = tmp_path/f"{name}.csv"
        pd.DataFrame({"capacity": 1.5+.1*x[:, 0]}).to_csv(path, index=False)
        cells.append(Cell(name, path, x, np.arange(len(x))))
    q = Cell("test", tmp_path/"no-capacity.csv", rng.normal(size=(14,16)), np.arange(14))
    api = SimpleNamespace(context_cap=30, subsample=lambda ids,*_: (ids[::2], None))
    original = model.predictions(cells, [q], api, 4, None, 2., [model.NAME])[model.NAME]
    q.X[6:] = 1e5
    for cell in cells:
        table = pd.read_csv(cell.path)
        table.loc[1::2, "capacity"] += 5.
        table.to_csv(cell.path, index=False)
    changed = model.predictions(cells, [q], api, 4, None, 2., [model.NAME])[model.NAME]
    np.testing.assert_allclose(original[:6], changed[:6], rtol=0, atol=1e-12)
    assert np.isfinite(changed).all()
