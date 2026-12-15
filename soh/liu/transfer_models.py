"""XJTU cohorts, Opt training and transfer regressors shared by the Liu experiments."""

from dataclasses import dataclass
from types import SimpleNamespace

from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset
import numpy as np
import pandas as pd
import torch

from soh.constants import (
    XJTU_BATCH_IMPROVEMENT_GROUPS as GROUPS,
    XJTU_TRANSFER_PHYSICS_EPOCHS as EPOCHS,
    XJTU_TRANSFER_PHYSICS_LOSS_GRID as LOSS_GRID,
    XJTU_TRANSFER_PHYSICS_OUT as OUT,
)
from soh.liu.pikan_author_honest_blends import adjacent_pairs, fused_epoch, offline_minmax
from soh.liu.pikan_causal_blend_search import scoreable
from soh.liu.pikan_xjtu_batch_improvement import available_folds, dataset, sensor_features
from soh.xjtu.xjtu_b1_cellwise_upgrade import poly_ridge


@dataclass
class Cohort:
    frame: pd.DataFrame
    views: dict
    folds: dict
    test_paths: list


def data_for(labels):
    cohorts = {}
    for label in labels:
        frame, views, test_paths = dataset(label)
        cohorts[label] = Cohort(frame, views, available_folds(label, frame), test_paths)
    return cohorts


def opt_features(frame, views):
    return offline_minmax(frame, views["CatBoost_raw"][:, :17])


def fit_small_opt(model_class, frame, x, held, cfg, snapshot="mean", seed=42):
    left, right = adjacent_pairs(frame, scoreable(frame))
    assert len(left)
    y = frame.target.to_numpy(dtype=np.float32)[:, None]
    rows = TensorDataset(*(torch.as_tensor(a, device="cuda") for a in (x[left], x[right], y[left], y[right])))
    alpha, beta = LOSS_GRID[cfg]
    settings = SimpleNamespace(save_folder=None, log_dir=None, alpha=alpha, beta=beta,
                               warmup_epochs=18, warmup_lr=.0015, epochs=EPOCHS[-1],
                               lr=.01, final_lr=.0002, lr_F=.001)
    torch.manual_seed(seed)
    model = model_class(settings)
    rng = torch.Generator(device="cuda").manual_seed(10 * seed)
    z = torch.as_tensor(held, device="cuda", dtype=torch.float32)
    selected_epochs = EPOCHS if snapshot == "mean" else (int(snapshot),)
    estimates = {}
    try:
        for epoch in range(1, selected_epochs[-1] + 1):
            fused_epoch(model, rows, 256, rng)
            model.scheduler.step()
            if epoch in selected_epochs:
                model.eval()
                with torch.inference_mode():
                    estimates[f"{cfg}:{epoch}"] = torch.cat([model.predict(a).ravel() for a in z.split(4096)]).cpu().numpy()
    finally:
        model.clear_logger()
    if snapshot == "mean":
        estimates[f"{cfg}:mean"] = np.mean(list(estimates.values()), axis=0)
    assert all(np.isfinite(values).all() for values in estimates.values())
    return estimates


def save_oof(path, frame, fold, predictions):
    assert all(np.isfinite(p).all() for p in predictions.values())
    np.savez_compressed(path, cell=frame.cell.to_numpy(dtype=str), cycle=frame.cycle,
                        fold=frame.cell.map(fold).to_numpy(), **predictions)


def train_opt(label, cohort, model_class):
    folder = OUT / "retrospective" / label
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "opt_oof.npz"
    if cache.is_file():
        return
    frame = cohort.frame
    x = opt_features(frame, cohort.views)
    assignments = frame.cell.map(cohort.folds).to_numpy()
    combinations = [f"{cfg}:{epoch}" for cfg in LOSS_GRID for epoch in (*EPOCHS, "mean")]
    oof = {key: np.full(len(frame), np.nan) for key in combinations}
    for fold in (1, 2, 3):
        val = assignments == fold
        training = frame.loc[~val].reset_index(drop=True)
        assert set(training.cell).isdisjoint(frame.cell[val])
        for cfg in LOSS_GRID:
            for key, forecast in fit_small_opt(model_class, training, x[~val], x[val], cfg).items():
                oof[key][val] = forecast
        print(f"{label}: small-batch PIKAN fold {fold}/3", flush=True)
    save_oof(cache, frame, cohort.folds, oof)


def transfer_features(label, frame, views, track):
    base = sensor_features(frame, views, track)
    # Encode the shared charging family and the individual experimental protocol.
    protocol = np.eye(len(GROUPS))[GROUPS.index(label)]
    family = np.array([GROUPS.index(label) < 2, GROUPS.index(label) in {2, 3}], dtype=float)
    constants = np.broadcast_to(np.r_[protocol, family], (len(frame), len(protocol) + len(family)))
    if track == "causal":
        return np.column_stack([base, constants])
    relative_duration = frame.cycle.div(frame.groupby("cell").cycle.transform("max").clip(lower=1))
    return np.column_stack([base, relative_duration, constants])


def sampled_rows(frame):
    keep = scoreable(frame)
    rows = []
    for ids in frame.groupby("cell", sort=False).indices.values():
        ids = ids[keep[ids]]
        if len(ids) > 260:
            ids = ids[np.linspace(0, len(ids)-1, 260, dtype=int)]
        rows.extend(ids)
    return np.asarray(rows)


def fit_change_transfer(train, x, held, z, rows):
    first_train = train.groupby("cell", sort=False).head(1).index.to_numpy()
    first_held = held.groupby("cell", sort=False).head(1).index.to_numpy()
    starts = pd.Series(train.target.to_numpy()[first_train], index=train.cell.iloc[first_train])
    model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          StandardScaler(), Ridge(alpha=10))
    estimate = model.fit(x[first_train], starts.to_numpy()).predict(z[first_held])
    estimate = pd.Series(estimate, index=held.cell.iloc[first_held])
    residual = train.target.to_numpy() - train.cell.map(starts).to_numpy()
    ridge = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), poly_ridge(18))
    return held.cell.map(estimate).to_numpy() + ridge.fit(x[rows], residual[rows]).predict(z)


def fit_pooled(train, x, held, z):
    assert set(train.cell).isdisjoint(held.cell)
    rows = sampled_rows(train)
    y = train.target.to_numpy()[rows]
    count = train.iloc[rows].groupby("cell").cycle.transform("size").to_numpy()
    weight = 1 / count
    weight = weight / weight.mean()
    tree = CatBoostRegressor(iterations=560, depth=5, learning_rate=.045, l2_leaf_reg=4,
                             random_seed=137, verbose=False, allow_writing_files=False, thread_count=2)
    ridge = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), poly_ridge(22))
    extra = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                          ExtraTreesRegressor(n_estimators=160, min_samples_leaf=4, random_state=137, n_jobs=2))
    return {
        "TransferCatBoost": tree.fit(x[rows], y, sample_weight=weight).predict(z),
        "TransferRidge": ridge.fit(x[rows], y).predict(z),
        "TransferExtraTrees": extra.fit(x[rows], y, extratreesregressor__sample_weight=weight).predict(z),
        "TransferChangeRidge": fit_change_transfer(train, x, held, z, rows),
    }
