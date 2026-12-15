"""Compare Ridge, boosting and a boosted Ridge residual on Peng's held-out cells."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from soh.metrics import summarize
from soh.peng.challengers import FOLLOWUP_GROUPS
from soh.peng.data import context_features
from soh.peng.run_data import load_groups

MODELS = ["base_ridge", "boost", "correction"]


def fit_predict(x_train, y_train, x_eval, seed):
    ridge = Ridge(alpha=1).fit(x_train, y_train)
    residual = y_train - ridge.predict(x_train)
    correction = HistGradientBoostingRegressor(random_state=seed).fit(x_train, residual)
    boost = HistGradientBoostingRegressor(random_state=seed).fit(x_train, y_train)
    return {
        "base_ridge": ridge.predict(x_eval),
        "boost": boost.predict(x_eval),
        "correction": correction.predict(x_eval),
    }


def forecasts(train, query, api, seed, context, nominal, models):
    """Use the same training rows and feature order as the benchmark ensemble."""
    train_x, y, query_x = context_features(train, query, api, seed, context, nominal, ["history"])
    return fit_predict(train_x["history"], y, query_x["history"], seed)


def score(frame, prediction):
    cells = frame.index.get_level_values("cell").to_numpy()
    metrics, _ = summarize(cells, frame.target.to_numpy(), np.asarray(prediction))
    return metrics


def select_weight(validation):
    """Minimize macro RMSE on held-out validation batteries. Ties use the smaller weight."""
    records = []
    for weight in np.arange(101) / 100:
        prediction = validation.base_ridge + weight * validation.correction
        records.append({"weight": weight, **score(validation, prediction)})
    scores = pd.DataFrame(records)
    best = scores.loc[scores.macro_rmse_pp.idxmin(), "weight"]
    return float(best), scores


def test_scores(group, weight):
    records = []
    for seed, frame, incumbent in group.test_frames(MODELS, forecasts):
        predictions = {
            "ridge": frame.base_ridge,
            "boost": frame.boost,
            "corrected": frame.base_ridge + weight * frame.correction,
            "main": incumbent,
        }
        for model, prediction in predictions.items():
            records.append({"group": group.name, "seed": seed, "model": model, **score(frame, prediction)})
    return pd.DataFrame(records)


def run(root, out, run_dir=None):
    out.mkdir(parents=True, exist_ok=True)
    groups = list(load_groups(root, FOLLOWUP_GROUPS, run_dir))
    weights, validation = {}, []
    for group in groups:
        frame = group.validation_frame(MODELS, forecasts)
        weights[group.name], scores = select_weight(frame)
        scores.insert(0, "group", group.name)
        validation.append(scores)

    lock = out / "weights.json"
    if lock.exists() and json.loads(lock.read_bytes()) != weights:
        raise ValueError("Existing validation weights differ")
    lock.write_text(json.dumps(weights, indent=2), encoding="utf8")
    pd.concat(validation).to_csv(out / "validation.csv", index=False)

    test = pd.concat([test_scores(group, weights[group.name]) for group in groups])
    test.to_csv(out / "test_by_seed.csv", index=False)
    metrics = ["macro_rmse_pp", "macro_mape_pct"]
    test.groupby(["group", "model"])[metrics].median().to_csv(out / "summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path, help="Output of full_run containing peng, tabm and peng_neural")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.artifacts, args.output, args.run_dir)
