import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from soh.peng.data import Cell
from soh.peng.transfer import NAME, predictions
from soh.peng import pohlmann_gp


@pytest.mark.parametrize("model, predict", [(NAME, predictions), (pohlmann_gp.NAME, pohlmann_gp.predictions)])
def test_source_models_do_not_read_query_capacity_or_future_cycles(tmp_path, model, predict):
    rng = np.random.default_rng(42)
    train = []
    for i in range(4):
        x = rng.normal(size=(30, 16))
        path = tmp_path / f"{i}.csv"
        pd.DataFrame({"capacity": 1.8 + .1*x[:, 0]}).to_csv(path, index=False)
        train.append(Cell(str(i), path, x, np.arange(len(x))))
    query = Cell("new_cell", tmp_path/"no_capacity_file.csv", rng.normal(size=(120, 16)), np.arange(120))
    api = SimpleNamespace(context_cap=100, subsample=lambda rows,*args: (rows[:100],None),
                          data=SimpleNamespace(FEATURE_COLS=list(range(16))),
                          build_xy=lambda x,*args: np.column_stack((x, np.arange(len(x))/200)))
    prefix_size = 40
    before = predict(train, [query], api, 4, None, 2., [model])[model]
    query.X[prefix_size:] = 1e8
    after = predict(train, [query], api, 4, None, 2., [model])[model]
    np.testing.assert_array_equal(before[:prefix_size], after[:prefix_size])
