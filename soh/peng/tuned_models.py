"""Candidate grid for the battery-disjoint strict-online Peng experiment."""

from dataclasses import dataclass

import numpy as np
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from soh.causal_capacity import CANDIDATES, fit_candidate
from soh.constants import TABPFN_ESTIMATORS, SoHArchitecture
from soh.peng.evaluation import predict_fixed_batches
from soh.soh_models import fit_model, predict_model


@dataclass(frozen=True)
class Trial:
    name: str
    family: str
    view: str
    params: dict


def candidate_grid():
    grid = [Trial(c.name, c.family, c.view, {"physics_strength": c.physics_strength}) for c in CANDIDATES]
    for alpha in (0.1, 10.0):
        grid.append(Trial(f"ridge_{alpha:g}", "linear", "raw", {"alpha": alpha}))
    for depth, iterations, rate in ((4, 300, 0.06), (6, 450, 0.045), (8, 300, 0.07)):
        grid.append(Trial(f"catboost_d{depth}", "catboost", "trend", dict(depth=depth, iterations=iterations, learning_rate=rate)))
    for leaves, shrinkage in ((7, 2.0), (31, 1.0)):
        grid.append(Trial(f"histgb_l{leaves}", "histgb", "trend", dict(max_leaf_nodes=leaves, l2_regularization=shrinkage)))
    for family, settings in (("wang", ((32, 2, 20), (60, 3, 35))), ("kan", ((16, 1, 20), (24, 2, 35)))):
        for width, depth, epochs in settings:
            for physics in (False, True):
                pde, direction = (0.03, 0.3) if physics else (0.0, 0.0)
                name = f"{family}_{width}x{depth}_{'pi' if physics else 'data'}"
                grid.append(Trial(name, family, "raw", dict(width=width, depth=depth, epochs=epochs, pde=pde, direction=direction)))
    for view in ("raw", "history"):
        grid.append(Trial(f"tabpfn_{view}", "tabpfn", "peng_" + view, dict(n_estimators=TABPFN_ESTIMATORS, chunk=256)))
    return grid


def predict_trial(trial, x, y, cells, rows, query, seed, args, kan):
    legacy = next((c for c in CANDIDATES if c.name == trial.name), None)
    if legacy is not None:
        return fit_candidate(legacy, x, y, cells, rows, seed).predict(query)
    params = trial.params.copy()
    if trial.family == "linear":
        model = Ridge(**params)
    elif trial.family == "catboost":
        model = CatBoostRegressor(**params, random_seed=seed, thread_count=args.threads,
                                  allow_writing_files=False, verbose=False)
    elif trial.family == "histgb":
        model = HistGradientBoostingRegressor(**params, max_iter=200, min_samples_leaf=12,
                                              early_stopping=False, random_state=seed)
    elif trial.family in {"wang", "kan"}:
        epochs = params.pop("epochs")
        network = fit_model(SoHArchitecture(trial.family, **params), x, y, cells, cycles=rows,
                            epochs=epochs, seed=seed, device=args.device, kan=kan)
        return predict_model(network, query)
    elif trial.family == "tabpfn":
        from tabpfn import TabPFNRegressor

        chunk = params.pop("chunk")
        model = TabPFNRegressor(**params, model_path=args.checkpoint.resolve(), device=args.device, random_state=seed,
                                fit_mode="fit_with_cache", ignore_pretraining_limits=True)
        model.fit(x, y)
        filler = x[np.arange(chunk) % len(x)]
        return predict_fixed_batches(model, query, filler, audit=False)[0]
    else:
        raise ValueError(trial)
    return model.fit(x, y).predict(query)
