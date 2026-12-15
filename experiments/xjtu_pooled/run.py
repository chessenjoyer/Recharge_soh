"""Compare within-regime and pooled XJTU training on the original Peng holdout."""

import argparse
from itertools import product
import json
from pathlib import Path

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled import network
from experiments.xjtu_pooled.protocol import GROUPS, KEY, MODES, NOMINAL_AH, Protocol, flatten
from soh.metrics import pooled_scores, summarize
from soh.peng.data import targets
from soh.peng.protocol import locked


MODELS = ("ridge", "histgb", "catboost", "mlp")
SEEDS = (0, 1, 2, 3, 4)
SELECTION_SEED = 42
RESULTS = Path(__file__).parent / "results"


def train_predict(x, y, cells, query, seed):
    _, inverse, counts = np.unique(cells, return_inverse=True, return_counts=True)
    weight = 1. / counts[inverse]
    weight *= len(weight) / weight.sum()
    scaler = StandardScaler().fit(x, sample_weight=weight)
    ridge = Ridge(alpha=10.).fit(scaler.transform(x), y, sample_weight=weight)
    hist = HistGradientBoostingRegressor(max_iter=200, learning_rate=.055, max_leaf_nodes=15,
                                        l2_regularization=1., early_stopping=False, random_state=seed)
    cat = CatBoostRegressor(iterations=350, depth=6, learning_rate=.05, l2_leaf_reg=4,
                            random_seed=seed, thread_count=2, verbose=False, allow_writing_files=False)
    return dict(ridge=ridge.predict(scaler.transform(query)),
                histgb=hist.fit(x, y, sample_weight=weight).predict(query),
                catboost=cat.fit(x, y, sample_weight=weight).predict(query),
                mlp=network.predict(x, y, cells, query, seed))


def predict_split(protocol, source, query, seed):
    """Predict under all three training modes without reading held-out capacities."""
    both = None
    for mode in MODES:
        units = [(source[g], query[g]) for g in GROUPS] if mode == "separate" else [(flatten(source), flatten(query))]
        parts = []
        for train, held in units:
            x, y, ids, q = protocol.design(train, held, tagged=mode == "pooled_tagged")
            predictions = train_predict(x, y, ids, q, seed)
            if not all(np.isfinite(v).all() for v in predictions.values()):
                raise ValueError(f"{mode}: non-finite forecast")
            parts.append(protocol.rows(held).assign(**{f"{mode}__{k}": v for k, v in predictions.items()}))
        frame = pd.concat(parts).set_index(KEY, verify_integrity=True).sort_index()
        if both is not None and not both.index.equals(frame.index):
            raise ValueError("Mismatch between forecast keys")
        both = frame if both is None else both.join(frame, validate="one_to_one")
        print(f"  {mode} seed={seed}, {len(frame)} validation/test cycles", flush=True)
    return both


def labels(protocol, cells):
    units = flatten(cells)
    return protocol.rows(units).assign(target=targets(units, NOMINAL_AH)).set_index(KEY, verify_integrity=True)


def choose_weights(truth, forecasts, reference):
    """Choose one set of weights per training mode in 10% steps using out-of-fold predictions."""
    best = None
    for first in product(range(11), repeat=3):
        last = 10 - sum(first)
        if last < 0:
            continue
        w = np.array([*first, last]) / 10.
        errors = np.asarray(pooled_scores(truth, forecasts @ w))
        ratios = errors / reference
        key = (ratios.max(), ratios.mean(), int((w > 0).sum()))
        if best is None or key < best[0]:
            best = key, w
    return dict(zip(MODELS, best[1].tolist()))


def append_blends(frame, weights):
    for mode in MODES:
        columns = [f"{mode}__{m}" for m in MODELS]
        frame[f"{mode}__blend"] = frame[columns].to_numpy() @ [weights[mode][m] for m in MODELS]


def score_rows(frame, *, test):
    rows = []
    for group in GROUPS:
        part = frame.xs(group, level="group")
        for mode in MODES:
            for model in (*MODELS, "blend"):
                y, pred = part.target.to_numpy(), part[f"{mode}__{model}"].to_numpy()
                if test:
                    stats, _ = summarize(part.index.get_level_values("cell"), y, pred)
                    rmse, mape = stats["macro_rmse_pp"], stats["macro_mape_pct"]
                else:
                    rmse, mape = pooled_scores(y, pred)
                rows.append(dict(group=group, mode=mode, model=model, rmse_pp=rmse, mape_pct=mape,
                                 rows=len(part), cells=part.index.get_level_values("cell").nunique()))
    return pd.DataFrame(rows)


def select(protocol, output):
    folds = []
    for fold in range(3):
        print(f"Training validation fold {fold}", flush=True)
        source, valid = protocol.split(fold)
        frame = predict_split(protocol, source, valid, SELECTION_SEED)
        folds.append(frame.join(labels(protocol, valid), validate="one_to_one").assign(fold=fold))
    oof = pd.concat(folds, verify_integrity=True).sort_index()
    expected = labels(protocol, protocol.development).sort_index()
    pd.testing.assert_index_equal(oof.index, expected.index)
    np.testing.assert_array_equal(oof.target, expected.target)
    ref = np.asarray(pooled_scores(oof.target, oof["separate__catboost"]))
    weights = {mode: choose_weights(oof.target.to_numpy(), oof[[f"{mode}__{m}" for m in MODELS]].to_numpy(), ref)
               for mode in MODES}
    append_blends(oof, weights)
    locked(output / "plan.json", {"batteries": protocol.manifest(), "weights": weights,
                                  "validation_seed": SELECTION_SEED, "test_seeds": list(SEEDS),
                                  "primary_model": "catboost", "primary_metric": "test_rmse_pp"})
    score_rows(oof, test=False).to_csv(output / "validation.csv", index=False)
    oof.to_csv(output / "validation_predictions.csv.gz", compression={"method": "gzip", "mtime": 0})
    print(f"Locked plans using {len(oof)} development cycles", flush=True)


def score(protocol, output):
    plan = json.loads((output / "plan.json").read_bytes())
    if (plan["batteries"] != protocol.manifest() or plan["test_seeds"] != list(SEEDS)
            or set(plan["weights"]) != set(MODES)):
        raise ValueError("Frozen plan differs from the current split")
    source, test = protocol.split(None)
    by_seed, all_forecasts = [], []
    for seed in SEEDS:
        print(f"Final refit seed {seed}", flush=True)
        frame = predict_split(protocol, source, test, seed)
        append_blends(frame, plan["weights"])
        all_forecasts.append(frame.add_suffix(f"__s{seed}"))
    y = labels(protocol, test).sort_index()
    for seed, forecasts in zip(SEEDS, all_forecasts, strict=True):
        pd.testing.assert_index_equal(forecasts.index, y.index)
        frame = forecasts.rename(columns=lambda c: c.removesuffix(f"__s{seed}")).join(y, validate="one_to_one")
        by_seed.append(score_rows(frame, test=True).assign(seed=seed))
    raw = pd.concat([y, *all_forecasts], axis=1, verify_integrity=True)
    raw.to_csv(output / "test_predictions.csv.gz", compression={"method": "gzip", "mtime": 0})
    all_scores = pd.concat(by_seed, ignore_index=True)
    all_scores.to_csv(output / "test_by_seed.csv", index=False)
    keys = ["group", "mode", "model"]
    val = pd.read_csv(output / "validation.csv").set_index(keys, verify_integrity=True).add_prefix("val_")
    scores = all_scores.groupby(keys)[["rmse_pp", "mape_pct", "rows", "cells"]].median().add_prefix("test_")
    comparison = val.join(scores, validate="one_to_one").reset_index()
    comparison.to_csv(output / "comparison.csv", index=False)
    comparison.groupby(["mode", "model"])[["val_rmse_pp", "val_mape_pct", "test_rmse_pp", "test_mape_pct"]].mean().to_csv(
        output / "mean_by_regime.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--stage", choices=("all", "select", "score"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = Protocol(args.artifacts)
    with threadpool_limits(limits=2):
        if args.stage in ("select", "all"):
            select(protocol, args.output)
        if args.stage in ("score", "all"):
            score(protocol, args.output)


if __name__ == "__main__":
    main()
