"""XJTU CatBoost ablation with exactly 512 labeled training cycles per fitted model."""

import argparse
from pathlib import Path

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import GROUPS, MODES, NOMINAL_AH, Protocol, flatten
from soh.metrics import pooled_scores, summarize
from soh.peng.data import targets


BUDGET = 512
SEEDS = range(5)


def sample_rows(cells, seed, budget=BUDGET):
    """Sample without labels, cycling through batteries with available training rows."""
    if len(cells) < budget:
        raise ValueError(f"{len(cells)} cycles available, {budget} required")
    rng = np.random.default_rng(seed)
    names = rng.permutation(np.unique(cells))
    pools = [rng.permutation(np.flatnonzero(cells == name)) for name in names]
    chosen = []
    pos = 0
    while len(chosen) < budget:
        for indices in pools:
            if pos < len(indices):
                chosen.append(indices[pos])
                if len(chosen) == budget:
                    break
        pos += 1
    return np.sort(chosen)


def split_predictions(protocol, source, query, seed):
    all_modes = []
    for mode in MODES:
        units = [(source[g], query[g]) for g in GROUPS] if mode == "separate" else [(flatten(source), flatten(query))]
        for train, held in units:
            x, y, cells, q = protocol.design(train, held, tagged=mode == "pooled_tagged")
            idx = sample_rows(cells, seed)
            _, inverse, counts = np.unique(cells[idx], return_inverse=True, return_counts=True)
            weights = 1. / counts[inverse]
            weights *= len(idx) / weights.sum()
            model = CatBoostRegressor(iterations=350, depth=6, learning_rate=.05, l2_leaf_reg=4,
                                      random_seed=seed, thread_count=2, verbose=False, allow_writing_files=False)
            model.fit(x[idx], y[idx], sample_weight=weights)
            prediction = model.predict(q)
            table = protocol.rows(held).assign(mode=mode, seed=seed, prediction=prediction,
                                                target=targets(held, NOMINAL_AH))
            all_modes.append(table)
    return pd.concat(all_modes, ignore_index=True)


def evaluate(protocol, output):
    folds = []
    for fold in range(3):
        folds.append(split_predictions(protocol, *protocol.split(fold), seed=42))
        print(f"Fixed-budget validation fold {fold} finished", flush=True)
    valid = pd.concat(folds, ignore_index=True)
    holdout = protocol.split(None)
    tests = []
    for seed in SEEDS:
        tests.append(split_predictions(protocol, *holdout, seed=seed))
        print(f"Fixed-budget test seed {seed} finished", flush=True)
    test = pd.concat(tests, ignore_index=True)
    keys = ["mode", "group", "cell", "original_row"]
    if valid.duplicated(keys).any() or test.duplicated([*keys, "seed"]).any():
        raise ValueError("Duplicated forecast key")
    summaries = []
    for mode in MODES:
        for group in GROUPS:
            v = valid[(valid["mode"] == mode) & (valid.group == group)]
            t = test[(test["mode"] == mode) & (test.group == group)]
            reference_context = protocol.rows(holdout[1][group]).set_index(["cell", "original_row"]).sort_index()
            if not len(v) or t.seed.nunique() != len(SEEDS) or v.cell.nunique() != len(protocol.development[group]):
                raise ValueError(f"Unexpected validation or test cohort: {group}")
            rmse, mape = pooled_scores(v.target, v.prediction)
            scores = []
            for _, part in t.groupby("seed"):
                test_index = part.set_index(["cell", "original_row"]).sort_index().index
                if not test_index.equals(reference_context.index):
                    raise ValueError(f"Unexpected test rows: {group}")
                metrics, _ = summarize(part.cell, part.target, part.prediction)
                scores.append([metrics["macro_rmse_pp"], metrics["macro_mape_pct"]])
            test_rmse, test_mape = np.median(scores, axis=0)
            summaries.append(dict(group=group, mode=mode, model="catboost", labeled_rows_per_fit=BUDGET,
                                  val_cells=v.cell.nunique(), val_rows=len(v), val_rmse_pp=rmse, val_mape_pct=mape,
                                  test_cells=t.cell.nunique(), test_rows=len(reference_context),
                                  test_rmse_pp=test_rmse, test_mape_pct=test_mape))
    result = pd.DataFrame(summaries)
    output.mkdir(exist_ok=True, parents=True)
    result.to_csv(output / "fixed_budget_comparison.csv", index=False)
    print(result.groupby("mode")[["val_rmse_pp", "val_mape_pct", "test_rmse_pp", "test_mape_pct"]].mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        evaluate(Protocol(args.artifacts), args.output)


if __name__ == "__main__":
    main()
