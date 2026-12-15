"""Fit the fixed CPU controls and matched MLPs with identical training batches."""

import numpy as np
import torch
from catboost import CatBoostRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from torch import nn


class ModelSet:
    def __init__(self, x, y, cells, groups, rows, seed, spec):
        torch.set_num_threads(spec["thread_limit"])
        self.net_spec = spec["mlp"]
        counts = {cell: n for cell, n in zip(*np.unique(cells, return_counts=True))}
        group_cells = {group: len(set(cells[groups == group])) for group in np.unique(groups)}
        weight = np.array([1. / (counts[c] * group_cells[g]) for c, g in zip(cells, groups)])
        weight /= weight.mean()
        self.age = LinearRegression().fit(x[:, [16]], y, sample_weight=weight)
        self.cat = CatBoostRegressor(**spec["catboost"], random_seed=seed, thread_count=spec["thread_limit"],
                                    task_type="CPU", verbose=False, allow_writing_files=False)
        self.cat.fit(x, y, sample_weight=weight)
        self.scaler = StandardScaler().fit(x, sample_weight=weight)
        features = self.net_features(x)
        labels = torch.tensor((y - self.net_spec["label_center"]) / self.net_spec["label_scale"],
                              dtype=torch.float32)
        weights = torch.tensor(weight, dtype=torch.float32)
        lag = self.net_spec["physics_lag_rows"]
        pair_left = np.flatnonzero((cells[:-lag] == cells[lag:]) & (rows[lag:] - rows[:-lag] == lag))
        following = np.arange(len(y))
        following[pair_left] += lag
        following = torch.from_numpy(following)
        self.pair_count = len(pair_left)
        self.networks = {}
        for model, penalty in (("mlp", 0.), ("pi_mlp", self.net_spec["physics_weight"])):
            self.networks[model] = self.fit_net(features, labels, weights, following, seed, penalty)

    def net_features(self, x):
        limit = self.net_spec["feature_clip"]
        return torch.tensor(np.clip(self.scaler.transform(x), -limit, limit), dtype=torch.float32)

    def fit_net(self, x, y, weight, following, seed, penalty):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        h1, h2 = self.net_spec["hidden"]
        net = nn.Sequential(nn.Linear(x.shape[1], h1), nn.SiLU(), nn.Linear(h1, h2),
                            nn.SiLU(), nn.Linear(h2, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=self.net_spec["learning_rate"],
                                weight_decay=self.net_spec["weight_decay"])
        bs = self.net_spec["batch_size"]
        for _ in range(self.net_spec["epochs"]):
            order = rng.permutation(len(y))
            for offset in range(0, len(y), bs):
                ix = torch.from_numpy(order[offset:offset + bs])
                pred = net(x[ix]).flatten()
                error = (pred - y[ix]).square()
                if penalty:
                    change = net(x[following[ix]]).flatten() - pred
                    error = error + penalty * change.relu().square()
                loss = (weight[ix] * error).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        return net.eval()

    @torch.no_grad()
    def predict(self, x):
        features = self.net_features(x)
        results = {"age_linear": self.age.predict(x[:, [16]]), "catboost": self.cat.predict(x, thread_count=2)}
        for name, net in self.networks.items():
            scaled = net(features).flatten().numpy().astype(float)
            results[name] = self.net_spec["label_center"] + self.net_spec["label_scale"] * scaled
        if not all(np.isfinite(preds).all() for preds in results.values()):
            raise ValueError("Nonfinite predictions")
        return results
