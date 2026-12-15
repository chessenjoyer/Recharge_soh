from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from soh.peng.bias import METHODS, forecast
from soh.peng.data import Cell
from soh.peng.run_data import row_index


@pytest.mark.parametrize("method", METHODS)
def test_bias_uses_only_query_prefix_without_capacity(tmp_path, method):
    source = []
    for i in range(3):
        x = np.arange(20.).reshape(10, 2) + i
        path = tmp_path / f"source-{i}.csv"
        pd.DataFrame({"capacity": np.linspace(1., .8, 10) + .01*i}).to_csv(path, index=False)
        source.append(Cell(str(i), path, x, np.arange(10)))
    cell = Cell("query", tmp_path/"no-capacity.csv", source[0].X + .25, np.arange(10))
    group = SimpleNamespace(nominal=1., api=SimpleNamespace(context_cap=30, subsample=lambda ids,*_: (ids,None)))
    plan = {"method": method, "weight": .25}
    base = {"weights": {"model": 1.}, "span": 3}
    frame = pd.DataFrame({"model": np.linspace(.90,.77,10)}, index=row_index([cell]))
    full = forecast(source, [cell], group, 0, None, frame, base, plan)
    for n in (1, 3, 5, 8):
        short = Cell(cell.cell_id, cell.path, cell.X[:n], cell.rows[:n])
        prefix = forecast(source, [short], group, 0, None, frame.iloc[:n], base, plan)
        np.testing.assert_allclose(prefix, full[:n], atol=1e-12, rtol=0)
