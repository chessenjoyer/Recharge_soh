"""Source-only tuning of additional methods under the published Peng XJTU split."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.signal import savgol_coeffs
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
from soh.constants import (
    XJTU_MATCHED_UPGRADE_FILTERS as FILTERS,
    XJTU_MATCHED_UPGRADE_OUT as OUT,
    XJTU_MATCHED_UPGRADE_PRIOR as PRIOR,
)


class TrendKernel(RegressorMixin, BaseEstimator):
    """Ridge trend in age and charge descriptors with an RBF residual."""

    def __init__(self, alpha=0.3, scale=0.3):
        self.alpha = alpha
        self.scale = scale

    def fit(self, x, y):
        self.scaler_ = RobustScaler(quantile_range=(10, 90)).fit(x)
        z = self.scaler_.transform(x)
        self.trend_ = Ridge(alpha=8).fit(z, y)
        self.residual_ = KernelRidge(
            alpha=self.alpha, kernel="rbf", gamma=self.scale / z.shape[1]
        ).fit(z, y - self.trend_.predict(z))
        return self

    def predict(self, x):
        z = self.scaler_.transform(x)
        return self.trend_.predict(z) + self.residual_.predict(z)


def new_configurations():
    for c in (0.1, 1, 10):
        for gamma in (0.0125, 0.05):
            yield f"SVR raw C{c} gamma{gamma}", "raw", lambda seed, c=c, gamma=gamma: make_pipeline(
                RobustScaler(quantile_range=(10, 90)), SVR(C=c, gamma=gamma, epsilon=.001, cache_size=256))
    for alpha in (0.08, 0.4):
        for scale in (0.2, 1.0):
            yield f"TrendKernel raw a{alpha} scale{scale}", "raw", lambda seed, alpha=alpha, scale=scale: TrendKernel(
                alpha=alpha, scale=scale)
    for n in (3, 6, 10):
        yield f"PLS raw n{n}", "raw", lambda seed, n=n: make_pipeline(
            StandardScaler(), PLSRegression(n_components=n, scale=False))
    for leaves in (3, 12):
        yield f"ExtraTrees raw leaf{leaves}", "raw", lambda seed, leaves=leaves: ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=leaves, max_features=.9, random_state=seed, n_jobs=3)


def past_only_filter(frame, window, order):
    """At row t, use at most window observations through t from the same cell."""
    if window == 1:
        return frame
    out = frame.copy()
    weights = savgol_coeffs(window, order, pos=window - 1, use="conv")
    for positions in frame.groupby("cell", sort=False).indices.values():
        values = frame.prediction.to_numpy()[positions]
        if len(values) < window:
            continue
        filtered = values.copy()
        filtered[window - 1:] = np.convolve(values, weights, mode="valid")
        out.iloc[positions, out.columns.get_loc("prediction")] = np.clip(filtered, 0, 1.2)
    return out


def predict(matrices, model, seed):
    import soh.xjtu.xjtu_peng2026_benchmark as peng

    (x, y, _), (u, z, ids) = matrices
    author = peng.author_api()
    x, y = author.subsample(x, y, author.context_cap, seed)
    model.fit(x, y)
    return pd.DataFrame(dict(cell=ids, target=z, prediction=np.clip(model.predict(u).reshape(-1), 0, 1.2)))


def report_published():
    import soh.xjtu.xjtu_peng2026_benchmark as peng

    strict = json.loads((peng.ARCHIVES / "bexp56_strict_rerun_summary.json").read_text(encoding="utf-8"))["per_unit"]
    tab = json.loads((peng.ARCHIVES / "bexp60_strict_tabpfn_cpu_summary.json").read_text(encoding="utf-8"))["per_unit"]
    return {batch: min((value["median"] * 100, name) for name, value in {
        **strict[f"XJTU-{batch}"], **{f"tabpfn|{view}": value for view, value in tab[f"XJTU-{batch}"].items()},
    }.items()) for batch in peng.XJTU_BATCHES}


def run(batch, references, old_predictions):
    import soh.xjtu.xjtu_peng2026_benchmark as peng

    unit = peng.author_api().data.load_fit_unit("XJTU", batch, reader="strict_online")
    source, test = unit.train_cells, unit.test_cells
    original = json.loads((PRIOR / f"selection_{batch}.json").read_text(encoding="utf-8"))
    old_model = original["validation_winner"]
    prior_config, = [spec for spec in peng.configs() if spec[0] == old_model]
    if [a.cell_id for a in source] != original["train"] or [a.cell_id for a in test] != original["test"]:
        raise ValueError(f"Cell cohort differs from prior benchmark: {batch}")
    archive_predictions = old_predictions.loc[
        old_predictions.batch.eq(batch) & old_predictions.model.eq(old_model)]
    if archive_predictions.empty:
        raise ValueError(f"Missing archived row-level comparison for {batch}")

    configs = [prior_config, *new_configurations()]
    folds = list(LeaveOneGroupOut().split(np.zeros(len(source)), groups=[c.cell_id for c in source]))
    views = {spec[1] for spec in configs}
    folded = {
        view: [peng.matrices([source[i] for i in fit], [source[i] for i in held], view)
               for fit, held in folds]
        for view in views
    }
    options = []
    for name, view, build in configs:
        # A fixed inner seed avoids ranking models on the historical test.
        inner = pd.concat([predict(fold, build(42), 42) for fold in folded[view]], ignore_index=True)
        for window, order in FILTERS:
            rmse = peng.score(past_only_filter(inner, window, order))["rmse"]
            options.append(dict(batch=batch, model=name, view=view, window=window, order=order, val_rmse=rmse))
    options.sort(key=lambda row: (row["val_rmse"], row["window"]))
    winner = options[0]
    candidate = next(spec for spec in configs if spec[0] == winner["model"])
    rows = [dict(batch=batch, model=old_model, role="previous validation winner"),
            dict(batch=batch, model=winner["model"], role="current validation winner",
                 window=winner["window"], order=winner["order"], val_rmse=winner["val_rmse"])]
    (OUT / f"selection_{batch}.json").write_text(json.dumps({
        "train": original["train"], "test": original["test"], "test_rows": original["test_rows"],
        "validation": "leave-one-source-cell-out, cap 2048, seed 42",
        "selection": winner, "previous_model": old_model, "published": references[batch],
    }, indent=2), encoding="utf-8")
    endpoints = peng.matrices(source, test, candidate[1])
    metrics, prediction_rows = [], []
    for seed in peng.SEEDS:
        old = archive_predictions.loc[archive_predictions.seed.eq(seed), ["cell", "target", "prediction"]]
        current = predict(endpoints, candidate[2](seed), seed)
        if (not np.array_equal(old.cell, current.cell) or
                not np.allclose(old.target, current.target, atol=1e-12, rtol=0)):
            raise ValueError(f"Test row ID/target mismatch for {batch}, seed {seed}")
        filtered = past_only_filter(current, winner["window"], winner["order"])
        variants = ((rows[0], old), (rows[1], filtered))
        for setup, pred in variants:
            metrics.append(dict(**setup, seed=seed, **peng.score(pred)))
            prediction_rows.append(pred.assign(batch=batch, role=setup["role"], model=setup["model"], seed=seed))
    result = pd.DataFrame(metrics)
    med = result.groupby("role").rmse.median()
    print(f"{batch:9} {winner['model']:34} w={winner['window']:2d} | "
          f"new {med['current validation winner']:.4f}, previous {med['previous validation winner']:.4f}, "
          f"paper {references[batch][0]:.4f}", flush=True)
    return result, pd.concat(prediction_rows, ignore_index=True), pd.DataFrame(options)


def main():
    import soh.xjtu.xjtu_peng2026_benchmark as peng

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", choices=peng.XJTU_BATCHES, default=peng.XJTU_BATCHES)
    args = parser.parse_args()
    peng.author_api().data.DATA_ROOT = peng.CSV_ROOT
    OUT.mkdir(parents=True, exist_ok=True)
    references = report_published()
    old_predictions = pd.read_csv(PRIOR / "predictions.csv")
    with threadpool_limits(limits=3):
        results = [run(batch, references, old_predictions) for batch in args.batches]
    tables = {key: pd.concat(parts, ignore_index=True)
              for key, parts in zip(("metrics_per_seed", "predictions", "validation"), zip(*results))}
    for key, table in tables.items():
        table.to_csv(OUT / f"{key}.csv", index=False)
    marks = tables["metrics_per_seed"]
    summary = marks.groupby(["batch", "role", "model"], as_index=False)[["mae", "rmse", "mape", "worst_rmse"]].median()
    summary["paper_best_rmse"] = summary.batch.map({k: v[0] for k, v in references.items()})
    summary["paper_best_model"] = summary.batch.map({k: v[1] for k, v in references.items()})
    summary.to_csv(OUT / "metrics.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
