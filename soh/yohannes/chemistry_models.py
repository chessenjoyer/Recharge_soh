"""Small, validation-tuned models for inference from per-cycle charge summaries."""

import numpy as np
import torch
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch import nn

from soh.causal_capacity import BasisRegressor, Candidate
from soh.constants import DEFAULT_SEED
from soh.metrics import pooled_scores


def scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if p.ndim == 2 and p.shape[1] == 1:
        p = p[:, 0]
    rmse, mape = pooled_scores(y, p)
    return {"rmse_pp": rmse, "mape_pct": mape, "mae_pp": 100 * np.mean(abs(p - y))}


def neural_fit(x, y, cells, valid, y_valid, *, width, monotone, seed):
    """Fit an MLP. The optional penalty acts on consecutive training rows within each cell."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], width), nn.SiLU(), nn.Linear(width, width),
                          nn.SiLU(), nn.Linear(width, 1), nn.Flatten(start_dim=0))
    xt, xv = torch.from_numpy(x.copy()), torch.from_numpy(valid.copy())
    loc, scale = float(np.mean(y)), max(float(np.std(y)), 1e-5)
    yt = torch.tensor((y - loc) / scale, dtype=torch.float32)
    following = np.arange(len(y))
    following[:-1] += (cells[1:] == cells[:-1])
    nxt = torch.from_numpy(following)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0002)
    best, best_loss, best_epoch = None, np.inf, 0
    for epoch in range(1, 46):
        for ids in torch.randperm(len(y)).split(512):
            pred = model(xt[ids])
            loss = (pred - yt[ids]).square().mean()
            if monotone:
                change = model(xt[nxt[ids]]) - pred
                loss = loss + monotone * change.relu().square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = model(xv).numpy() * scale + loc
        cost = np.mean((val - y_valid) ** 2)
        if cost < best_loss:
            best_epoch, best_loss = epoch, cost
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 8:
            break
    model.load_state_dict(best)
    def predict(a):
        with torch.no_grad():
            return model(torch.from_numpy(a.copy())).numpy() * scale + loc
    return predict, best_epoch


def candidates(x, meta, selected=None):
    """Yield trained candidates with architecture metadata; only train and valid are consumed."""
    seq = np.arange(x["train"].shape[1])
    raw = np.r_[seq[:7], seq[-1]]
    train, valid = x["train"], x["valid"]
    rows = meta["train"]
    y, cells = rows.target.to_numpy(), rows.cell.to_numpy()
    def wanted(family, prefix):
        return selected is None or selected.get(family, "").startswith(prefix)
    for alpha in (0.1, 5.0):
        if not wanted("ridge", f"quadratic_raw_alpha{alpha}"):
            continue
        model = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge(alpha=alpha))
        model.fit(train[:, raw].astype(float), y)
        yield "ridge", f"quadratic_raw_alpha{alpha}", lambda a, m=model: m.predict(a[:, raw].astype(float))
    for basis in ("spline", "rbf"):
        for name, cols, weight in (("raw", raw, 0), ("history", seq, 8)):
            if not wanted(basis, f"pls_{basis}_{name}_penalty{weight}"):
                continue
            estimator = BasisRegressor(Candidate(basis, name, basis, weight), DEFAULT_SEED)
            estimator.fit(train[:, cols], y, cells, rows.cycle.to_numpy())
            yield basis, f"pls_{basis}_{name}_penalty{weight}", lambda a, m=estimator, c=cols: m.predict(a[:, c])
    for depth in (4, 7):
        if not wanted("CatBoost", f"depth{depth}_"):
            continue
        model = CatBoostRegressor(iterations=450, learning_rate=.055, depth=depth, thread_count=2,
                                  random_seed=DEFAULT_SEED, verbose=False, allow_writing_files=False)
        model.fit(train, y, eval_set=(valid, meta["valid"].target), early_stopping_rounds=45)
        yield "CatBoost", f"depth{depth}_trees{model.tree_count_}", model.predict
    for width, strength in ((32, 0), (64, 0), (32, 3), (64, 8)):
        family = "PI-MLP" if strength else "MLP"
        if not wanted(family, f"width{width}_penalty{strength}_"):
            continue
        predict, epoch = neural_fit(train, y, cells, valid, meta["valid"].target.to_numpy(),
                                    width=width, monotone=strength, seed=DEFAULT_SEED)
        yield family, f"width{width}_penalty{strength}_epoch{epoch}", predict
