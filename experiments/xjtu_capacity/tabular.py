"""Vary tree size, Ridge regularization, and MLP width on the pooled development folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled import network
from experiments.xjtu_pooled.protocol import KEY, Protocol, flatten

RESULTS = Path(__file__).parent / "results"
REFERENCE = RESULTS.parents[1] / "xjtu_pooled/results/validation_predictions.csv.gz"
SEED = 42


def forecasts(x, y, cells, q):
    _, ids, counts = np.unique(cells, return_inverse=True, return_counts=True)
    weights = 1. / counts[ids]
    weights /= weights.mean()
    scaler = StandardScaler().fit(x, sample_weight=weights)
    z, v = scaler.transform(x), scaler.transform(q)
    for alpha in (10, 1, .1, 100):
        model = Ridge(alpha=alpha).fit(z, y, sample_weight=weights)
        yield f"ridge__alpha{alpha:g}", model.predict(v)
    for leaves in (15, 31, 63):
        model = HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=leaves, learning_rate=.055,
                                              l2_regularization=1, early_stopping=False, random_state=SEED)
        yield f"histgb__leaves{leaves}", model.fit(x, y, sample_weight=weights).predict(q)
    for depth in (6, 7, 8):
        model = CatBoostRegressor(iterations=350, depth=depth, learning_rate=.05, l2_leaf_reg=4,
                                  random_seed=SEED, thread_count=2, verbose=False, allow_writing_files=False)
        model.fit(x, y, sample_weight=weights)
        yield f"catboost__depth{depth}", model.predict(q)
    for width in (32, 64, 128):
        yield f"mlp__width{width}", network.predict(x, y, cells, q, SEED, width=width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    protocol = Protocol(args.artifacts)
    ref = pd.read_csv(REFERENCE).set_index(KEY, verify_integrity=True).sort_index()
    frames = []
    for fold in range(3):
        source, valid = map(flatten, protocol.split(fold))
        idx = protocol.rows(valid).set_index(KEY, verify_integrity=True).index
        if not (ref.loc[idx, "fold"] == fold).all():
            raise ValueError(f"Unmatched validation cells in fold {fold}")
        frame = pd.DataFrame(dict(forecasts(*protocol.design(source, valid, tagged=True))), index=idx)
        frames.append(frame)
        print(f"Completed fold {fold}, {len(idx)} validation cycles", flush=True)
    table = pd.concat(frames, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(table.index, ref.index)
    for name in ("ridge__alpha10", "histgb__leaves15", "catboost__depth6", "mlp__width32"):
        model = name.split("__")[0]
        np.testing.assert_allclose(table.pop(name), ref["pooled_tagged__" + model], rtol=0, atol=1e-7)
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "tabular_validation.csv.gz", compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
