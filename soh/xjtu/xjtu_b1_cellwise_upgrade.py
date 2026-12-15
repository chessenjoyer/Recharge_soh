"""Tune XJTU B1 SoH models on whole held-out training cells."""

from functools import partial
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, RobustScaler, StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from soh.xjtu.xjtu_matched_upgrade import past_only_filter, TrendKernel
from soh.xjtu.xjtu_transformer_pikan_2c import archived_predictions, read_source
from soh.xjtu.xjtu_pikan_matched_upgrade import score, verify_truth
from soh.constants import (
    ARTIFACTS as ART,
    SOURCES_ROOT as PIKAN_SOURCE,
    XJTU_B1_CELLWISE_UPGRADE_FILTERS as FILTERS,
    XJTU_B1_CELLWISE_UPGRADE_OUT as OUT,
    XJTU_PIKAN_MATCHED_UPGRADE_DATA as DATA,
)


def load_cells():
    source = json.loads((ART / "pikan_reference/data_protocol.json").read_text(encoding="utf-8"))
    previous = json.loads((ART / "pikan_fixed10_gpu/protocol.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    if digest != previous["data_sha256"]:
        raise ValueError("Wrong PIKAN benchmark tensors")
    pools = read_source(source)
    x_normalized, raw, rows = [], [], []
    for part in ("train", "test"):
        profiles, pairs = pools[part]
        for cell, normalized in zip(source[f"{part}_batteries"], profiles, strict=True):
            cycle = pairs.loc[pairs.cell.eq(cell), "cycle"].to_numpy()
            path = PIKAN_SOURCE / "Data/XJTU data" / f"2C_battery-{cell}.csv"
            measurements = pd.read_csv(path).iloc[cycle].reset_index(drop=True)
            target = normalized[:-1, -1]
            np.testing.assert_array_equal((measurements.pop("capacity").to_numpy() / 2).astype(np.float32), target)
            measurements["cycle"] = cycle
            raw.append(measurements)
            x_normalized.append(normalized[:-1, :-1])
            rows.append(pd.DataFrame(dict(cell=cell, cycle=cycle, target=target, part=part)))
    frame = pd.concat(rows, ignore_index=True)
    x_normalized = np.concatenate(x_normalized)
    test = frame.part.eq("test").to_numpy()
    with np.load(DATA, allow_pickle=False) as archive:
        np.testing.assert_array_equal(x_normalized[test], archive["test_x1"])
        verify_truth(archive["test_y1"], frame.target.to_numpy()[test])
    return frame, pd.concat(raw, ignore_index=True), x_normalized, previous["config"]["seeds"], digest


def feature_views(frame, raw, normalized):
    # The author and joint views preserve the retrospective normalization used in PIKAN.
    physical = raw.assign(
        total_charge=raw["CC Q"] + raw["CV Q"],
        total_time=raw["CC charge time"] + raw["CV charge time"],
        cv_charge_fraction=raw["CV Q"] / (raw["CC Q"] + raw["CV Q"]),
        cv_time_fraction=raw["CV charge time"] / (raw["CC charge time"] + raw["CV charge time"]),
        sqrt_cycle=np.sqrt(raw.cycle + 1),
    )
    signal = physical.drop(columns=["cycle", "sqrt_cycle"])
    groups = signal.groupby(frame.cell, sort=False)
    initial = groups.transform("first")
    smooth = groups.transform(lambda x: x.ewm(span=9, adjust=False).mean())
    drift = smooth - initial
    recent_change = smooth - groups.shift(8).fillna(initial)
    history = np.column_stack([physical, smooth, drift, recent_change])
    return {
        "author": normalized,
        "raw": raw.to_numpy(),
        "physical": physical.to_numpy(),
        "history": history,
        "joint": np.column_stack([normalized, physical]),
        "charge": physical[[
            "CC Q", "CV Q", "CC charge time", "CV charge time", "total_charge",
            "cv_time_fraction", "current mean", "voltage slope", "cycle", "sqrt_cycle",
        ]].to_numpy(),
    }


def configurations():
    for view in ("author", "raw", "physical", "joint", "charge", "history"):
        for alpha in (1, 12, 60):
            yield "PolyRidge", view, dict(alpha=alpha), partial(
                poly_ridge, alpha=alpha,
            )
        for scale in (.07, .5, 2):
            for alpha in (.015, .15):
                yield "TrendKernel", view, dict(scale=scale, alpha=alpha), partial(
                    TrendKernel, alpha=alpha, scale=scale,
                )
        for gamma in (.005, .025):
            for c in (.25, 2):
                yield "SVR", view, dict(gamma=gamma, C=c), partial(svr, gamma=gamma, c=c)
        for depth in (4, 6):
            yield "CatBoost", view, dict(depth=depth), partial(catboost, depth=depth)
    for view in ("raw", "author", "charge"):
        for gamma in (.003, .015):
            yield "KernelRidge", view, dict(gamma=gamma), partial(kernel_ridge, gamma=gamma)


def poly_ridge(alpha):
    return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                         StandardScaler(), Ridge(alpha=alpha))


def kernel_ridge(gamma):
    return make_pipeline(StandardScaler(), KernelRidge(alpha=.02, kernel="rbf", gamma=gamma))


def svr(gamma, c):
    return make_pipeline(RobustScaler(quantile_range=(10, 90)), SVR(C=c, gamma=gamma, epsilon=.001))


def catboost(depth):
    return CatBoostRegressor(depth=depth, iterations=700, learning_rate=.04, l2_leaf_reg=5,
                             random_seed=42, thread_count=3, verbose=False, allow_writing_files=False)


def filtered(meta, prediction, window, order):
    return past_only_filter(meta.assign(prediction=prediction), window, order).prediction.to_numpy()


def blend_predictions(predictions, weights):
    return np.column_stack(list(predictions.values())) @ weights


def fit_blend(oof, y, weights_per_row=None):
    if weights_per_row is None:
        weights_per_row = np.ones_like(y)
    n = len(oof)
    initial = np.full(n, 1 / n)

    def loss(w):
        residual = (blend_predictions(oof, w) - y) * 100
        return np.average(residual ** 2, weights=weights_per_row) + .005 * np.sum((w - initial) ** 2)

    result = minimize(loss, initial, method="SLSQP", bounds=[(0, 1)] * n,
                      constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                      options={"ftol": 1e-12})
    if not result.success:
        raise ValueError(result.message)
    return result.x


def summarize(test, anchors, predictions, val_predictions, dev):
    per_cell, rows = [], []
    for name, forecast in {**anchors, **predictions}.items():
        for cell, group in test.groupby("cell", sort=False):
            per_cell.append(dict(model=name, cell=cell, rows=len(group), **score(group.target, forecast[group.index])))
        rows.append(dict(model=name, **score(test.target, forecast),
                         cv_rmse=score(dev.target, val_predictions[name])["rmse"] if name in val_predictions else None))
    report = pd.DataFrame(rows).sort_values("rmse")
    report.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(per_cell).to_csv(OUT / "metrics_per_cell.csv", index=False)
    test.assign(**anchors, **predictions).to_csv(OUT / "predictions.csv", index=False)
    print(report.round(5).to_string(index=False), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame, raw, normalized, seeds, digest = load_cells()
    features = feature_views(frame, raw, normalized)
    fitting = frame.part.eq("train").to_numpy()
    dev = frame.loc[fitting].reset_index(drop=True)
    test = frame.loc[~fitting].reset_index(drop=True)
    y = dev.target.to_numpy()
    folds = list(LeaveOneGroupOut().split(dev, groups=dev.cell))
    validation = []
    by_family, candidates = {}, {}
    with threadpool_limits(limits=3):
        for index, (family, view, params, build) in enumerate(configurations()):
            x = features[view][fitting]
            oof = np.empty(len(y))
            for train, valid in folds:
                oof[valid] = build().fit(x[train], y[train]).predict(x[valid])
            for window, order in FILTERS:
                forecast = filtered(dev, oof, window, order)
                report = dict(config=index, family=family, view=view, **params, window=window, order=order,
                              **score(y, forecast))
                validation.append(report)
                if family not in by_family or report["rmse"] < by_family[family]["rmse"]:
                    by_family[family] = report
                    candidates[family] = (build, forecast)
            if (index + 1) % 12 == 0:
                print(f"{index + 1} configurations finished", flush=True)

        winner = min(by_family, key=lambda name: by_family[name]["rmse"])
        val = {name: candidate[1] for name, candidate in candidates.items()}
        weights = fit_blend(val, y)
        val_blend = blend_predictions(val, weights)
        selected = "OOF blend" if score(y, val_blend)["rmse"] < by_family[winner]["rmse"] else winner
        selection = dict(
            data_sha256=digest, train_cells=dev.cell.unique().tolist(), test_cells=test.cell.unique().tolist(),
            validation="Leave-one-training-cell-out on six source cells",
            training_rows=len(dev), test_rows=len(test), by_family=by_family, selected=selected,
            blend=dict(zip(candidates, weights.tolist())),
        )
        (OUT / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        pd.DataFrame(validation).sort_values("rmse").to_csv(OUT / "validation.csv", index=False)

        forecasts = {}
        for family, (build, _) in candidates.items():
            config = by_family[family]
            x = features[config["view"]]
            fitted = build().fit(x[fitting], y)
            joblib.dump(fitted, OUT / f"{family}.joblib")
            forecasts[family] = filtered(test, fitted.predict(x[~fitting]), config["window"], config["order"])
        forecasts["OOF blend"] = blend_predictions(forecasts, weights)
        val["OOF blend"] = val_blend
        dev.assign(**val).to_csv(OUT / "oof_predictions.csv", index=False)
    anchors = {"PIKAN 10-checkpoint ensemble": np.mean(archived_predictions(test.target.to_numpy(), seeds), axis=0)}
    summarize(test, anchors, forecasts, val, dev)
    print(f"Selected from validation: {selected}", flush=True)


if __name__ == "__main__":
    main()
