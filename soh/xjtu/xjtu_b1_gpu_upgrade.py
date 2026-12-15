"""Compare trend-constrained neural regressors on the XJTU B1 cell split."""

from dataclasses import asdict
import json

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import LeaveOneGroupOut
from torch import nn
from torch.nn import functional as F

from recharge_baseline.pikan_catboost import author_module
from soh.xjtu.xjtu_b1_cellwise_upgrade import feature_views, filtered, fit_blend, load_cells
from soh.xjtu.xjtu_transformer_pikan_2c import archived_predictions
from soh.xjtu.xjtu_pikan_matched_upgrade import score
from soh.constants import (
    XJTU_B1_GPU_UPGRADE_CONFIGS as CONFIGS,
    XJTU_B1_GPU_UPGRADE_EPOCHS as EPOCHS,
    XJTU_B1_GPU_UPGRADE_FILTERS as FILTERS,
    XJTU_B1_GPU_UPGRADE_OUT as OUT,
)


def lagged_rows(meta, lag):
    idx = np.arange(len(meta))
    previous = pd.Series(idx).groupby(meta.cell, sort=False).shift(lag).fillna(pd.Series(idx)).to_numpy(int)
    return previous


def train(config, seed, kan, x, meta, indices, device, *, epochs=EPOCHS, batch_size=512):
    torch.manual_seed(seed)
    fit_x = x[indices]
    median = np.median(fit_x, axis=0)
    low, high = np.quantile(fit_x, [.10, .90], axis=0)
    scale = np.maximum((high - low) / 2, np.maximum(np.std(fit_x, axis=0) * .1, 1e-10))
    train_x = torch.from_numpy(np.tanh((fit_x - median) / scale / 1.5).astype(np.float32)).to(device)
    y_fit = meta.target.to_numpy()[indices]
    center, spread = float(y_fit.mean()), float(y_fit.std())
    y = torch.as_tensor((y_fit - center) / spread, device=device, dtype=torch.float32)
    dev = meta.iloc[indices].reset_index(drop=True)
    last = torch.from_numpy(lagged_rows(dev, 12)).to(device)
    d = train_x.shape[1]
    if config.model == "KAN":
        model = kan([d, 24, 12, 1]).to(device)
    else:
        model = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.003)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=.0002)
    for _ in range(epochs):
        for batch in torch.randperm(len(y), device=device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            if config.trend:
                before = last[batch]
                z = model(torch.cat((train_x[batch], train_x[before]))).ravel()
                pred, prior = z.chunk(2)
                delta = pred - prior
                measured_delta = y[batch] - y[before]
                change_loss = F.smooth_l1_loss(delta, measured_delta, beta=.12)
                rise = F.relu(delta - .002 / spread).square().mean()
                penalty = config.trend * (change_loss + rise)
            else:
                pred = model(train_x[batch]).ravel()
                penalty = 0
            loss = F.smooth_l1_loss(pred, y[batch], beta=.18) + penalty
            loss.backward()
            optimizer.step()
        decay.step()
    return model.eval(), dict(median=median, scale=scale, center=center, spread=spread)


@torch.inference_mode()
def predict(model, scaler, x, device):
    inputs = np.tanh((x - scaler["median"]) / scaler["scale"] / 1.5)
    values = model(torch.as_tensor(inputs, dtype=torch.float32, device=device)).cpu().numpy().ravel()
    return scaler["center"] + scaler["spread"] * values


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    frame, raw, normalized, seeds, digest = load_cells()
    kan = author_module().KAN
    features = feature_views(frame, raw, normalized)
    fit = frame.part.eq("train").to_numpy()
    dev, test = (frame.loc[mask].reset_index(drop=True) for mask in (fit, ~fit))
    folds = list(LeaveOneGroupOut().split(dev, groups=dev.cell))
    y = dev.target.to_numpy()
    trials = []
    candidates = {}
    for i, config in enumerate(CONFIGS):
        dataset = features[config.view][fit]
        oof = np.empty(len(dev))
        for train_rows, valid_rows in folds:
            model, scaler = train(config, 42, kan, dataset, dev, train_rows, device)
            oof[valid_rows] = predict(model, scaler, dataset[valid_rows], device)
        for window, order in FILTERS:
            forecast = filtered(dev, oof, window, order)
            row = dict(i=i, **asdict(config), window=window, order=order, **score(y, forecast))
            current = candidates.get(config.model)
            if current is None or row["rmse"] < current[0]["rmse"]:
                candidates[config.model] = (row, forecast)
            trials.append(row)
        print(f"{i + 1}/{len(CONFIGS)} {config} OOF RMSE={score(y, oof)['rmse']:.4f}", flush=True)
    weights = fit_blend({name: value[1] for name, value in candidates.items()}, y)
    selection = dict(
        data_sha256=digest, validation="leave-one-training-cell-out", epochs=EPOCHS,
        train_cells=dev.cell.unique().tolist(), test_cells=test.cell.unique().tolist(),
        models={name: value[0] for name, value in candidates.items()}, seeds=seeds,
        blend=dict(zip(candidates, weights.tolist())),
    )
    (OUT / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    pd.DataFrame(trials).sort_values("rmse").to_csv(OUT / "validation.csv", index=False)
    dev.assign(**{name: value[1] for name, value in candidates.items()}).to_csv(OUT / "oof_predictions.csv", index=False)

    all_predictions = {"PIKAN 10-checkpoint ensemble": np.mean(archived_predictions(test.target.to_numpy(), seeds), axis=0)}
    prediction_sets = {}
    labels = test.target.to_numpy()
    results = []
    for name, (row, _) in candidates.items():
        config = CONFIGS[row["i"]]
        x = features[config.view]
        prediction_sets[name] = []
        for seed in seeds:
            model, scaler = train(config, seed, kan, x[fit], dev, np.arange(len(dev)), device)
            forecast = predict(model, scaler, x[~fit], device)
            forecast = filtered(test, forecast, row["window"], row["order"])
            prediction_sets[name].append(forecast)
            results.append(dict(model=name, seed=seed, **score(labels, forecast)))
            payload = dict(
                model=model.cpu().state_dict(),
                scaler={k: torch.as_tensor(v) for k, v in scaler.items()},
            )
            torch.save(payload, OUT / f"{name}_seed{seed}.pt")
            print(f"Final {name} seed {seed}", flush=True)
        all_predictions[name] = np.mean(prediction_sets[name], axis=0)
    all_predictions["Neural OOF blend"] = np.column_stack([all_predictions[k] for k in candidates]) @ weights
    test.assign(**all_predictions).to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(results).to_csv(OUT / "metrics_per_seed.csv", index=False)
    table = pd.DataFrame([dict(model=name, **score(labels, prediction)) for name, prediction in all_predictions.items()])
    table.to_csv(OUT / "metrics.csv", index=False)
    print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
