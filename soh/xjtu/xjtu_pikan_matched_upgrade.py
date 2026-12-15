"""Compare additional models on the exact archived XJTU PIKAN 2C tensors."""

import hashlib
import json
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from recharge_baseline.pikan_catboost import author_module
from soh.xjtu.xjtu_matched_upgrade import new_configurations
from soh.constants import (
    ARTIFACTS as ART,
    XJTU_PIKAN_MATCHED_UPGRADE_DATA as DATA,
    XJTU_PIKAN_MATCHED_UPGRADE_OUT as OUT,
)


def score(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if y.ndim != 1 or y.size == 0 or p.shape != y.shape:
        raise ValueError("Expected nonempty, aligned vectors of targets and predictions")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Targets and predictions must be finite")
    error = p - y
    return dict(rmse=float(100 * np.sqrt(np.mean(error ** 2))), mae=float(100 * np.mean(np.abs(error))),
                mape=float(100 * np.mean(np.abs(error) / np.abs(y))))


def verify_truth(actual, expected):
    if not np.array_equal(np.asarray(actual).reshape(-1), expected):
        raise ValueError("The test target differs from the original PIKAN protocol")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((ART / "pikan_fixed10_gpu/protocol.json").read_text(encoding="utf-8"))
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != protocol["data_sha256"]:
        raise ValueError("PIKAN benchmark tensor hash mismatch")
    with np.load(DATA, allow_pickle=False) as archive:
        x = np.concatenate([archive["train_x1"], archive["train_x2"]])
        y = np.concatenate([archive["train_y1"], archive["train_y2"]]).ravel()
        xv, xt = archive["validation_x1"], archive["test_x1"]
        yv, yt = archive["validation_y1"].ravel(), archive["test_y1"].ravel()

    val, test, grid, selection = {}, {}, [], {}
    seeds = protocol["config"]["seeds"]
    model_class = author_module().Solution_u
    pikan_by_seed, pikan_checkpoint, catboost_by_seed = [], [], []
    torch.set_num_threads(3)
    xvt = torch.from_numpy(np.concatenate([xv, xt])).float()
    with torch.inference_mode():
        for seed in seeds:
            pikan = ART / f"pikan_fixed10_gpu/seed{seed}/group01"
            catboost = ART / f"catboost_fixed10/seed{seed}/group01"
            model = model_class()
            checkpoint = torch.load(pikan / "model.pth", map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["solution_u"])
            pikan_prediction = model.eval()(xvt).numpy().ravel()
            with np.load(pikan / "final_predictions.npz", allow_pickle=False) as reference:
                verify_truth(reference["truth"], yt)
                np.testing.assert_allclose(pikan_prediction[len(xv):], reference["prediction"].ravel(), atol=3e-6)
            verify_truth(np.load(pikan / "true_label.npy", allow_pickle=False), yt)
            pikan_checkpoint.append(np.load(pikan / "pred_label.npy", allow_pickle=False).ravel())
            previous = CatBoostRegressor()
            previous.load_model(str(catboost / "model.cbm"))
            cat_prediction = previous.predict(np.concatenate([xv, xt]))
            with np.load(catboost / "predictions.npz", allow_pickle=False) as reference:
                verify_truth(reference["truth"], yt)
                np.testing.assert_allclose(cat_prediction[len(xv):], reference["prediction"].ravel(), atol=1e-12)
            pikan_by_seed.append(pikan_prediction)
            catboost_by_seed.append(cat_prediction)
    anchors = {"PIKAN final ensemble (10 seeds)": pikan_by_seed,
               "CatBoost ensemble (10 seeds)": catboost_by_seed}
    for name, predictions in anchors.items():
        val[name], test[name] = np.split(np.mean(predictions, axis=0), [len(xv)])

    with threadpool_limits(limits=3):
        for name, _, build in new_configurations():
            model = build(42).fit(x, y)
            dev = model.predict(xv).reshape(-1)
            metrics = score(yv, dev)
            grid.append(dict(model=name, **metrics))
            family = name.split()[0]
            if family not in selection or metrics["rmse"] < selection[family]["validation_rmse"]:
                val[family] = dev
                selection[family] = dict(model=name, validation_rmse=metrics["rmse"], fitted=model)

    stack = np.column_stack(list(val.values()))
    weights = minimize(lambda w: np.mean((stack @ w - yv) ** 2) * 1e4,
                       np.full(stack.shape[1], 1 / stack.shape[1]), method="SLSQP",
                       bounds=[(0, 1)] * stack.shape[1],
                       constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                       options={"ftol": 1e-12, "maxiter": 100})
    if not weights.success:
        raise ValueError(f"Validation blending failed: {weights.message}")
    models = list(val)
    best = min(models, key=lambda k: score(yv, val[k])["rmse"])
    frozen = dict(archived_tensor_hash=protocol["data_sha256"], train_pairs=len(x) // 2,
                  validation_endpoints=len(yv), test_endpoints=len(yt), validation_winner=best,
                  tuned={k: {e: v for e, v in s.items() if e != "fitted"} for k, s in selection.items()},
                  blend=dict(zip(models, weights.x.tolist())))
    (OUT / "selection.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")

    for name, item in selection.items():
        test[name] = item["fitted"].predict(xt).reshape(-1)
    test["Validation blend"] = np.column_stack([test[name] for name in models]) @ weights.x
    val["Validation blend"] = stack @ weights.x
    test["PIKAN checkpoint ensemble (reference)"] = np.mean(pikan_checkpoint, axis=0)
    rows = [dict(model=name, **score(yt, prediction), validation_rmse=score(yv, val[name])["rmse"] if name in val else None)
            for name, prediction in test.items()]
    for name, predictions in {**anchors, "PIKAN checkpoint ensemble (reference)": pikan_checkpoint}.items():
        all_metrics = [score(yt, item[-len(yt):]) for item in predictions]
        rows.append(dict(model=name.replace("ensemble", "single-run mean"), **pd.DataFrame(all_metrics).mean().to_dict(),
                         validation_rmse=None))
    pd.DataFrame(grid).sort_values("rmse").to_csv(OUT / "validation.csv", index=False)
    pd.DataFrame(dict(target=yt, **test)).to_csv(OUT / "predictions.csv", index=False)
    table = pd.DataFrame(rows).sort_values("rmse")
    table.to_csv(OUT / "metrics.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
