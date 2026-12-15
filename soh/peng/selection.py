"""Model selection on Peng's training cells."""

from catboost import CatBoostRegressor
import numpy as np

from soh.constants import BENCHMARK_THREADS, SOH_ARCHITECTURES, SOH_TABPFN
from soh.peng.data import FEATURE_VIEWS, build_features, cell_rows, source_bounds, source_folds, targets
from soh.peng.evaluation import rank_source_predictions
from soh.soh_models import battery_weights, fit_model, predict_model


def candidates(include_tabpfn):
    configs = {config.name: config for config in SOH_ARCHITECTURES}
    choices = {(family if view == "raw" else f"{family}_{view}"): (configs[family], view)
               for family in ("ridge", "histgb") for view in FEATURE_VIEWS}
    for model in ("wang_32x2", "wang_32x2_data", "kan_16x1", "kan_16x1_data"):
        choices[model] = configs[model], "history"
    for view in ("raw", "history"):
        choices[f"catboost_{view}"] = None, view
    if include_tabpfn:
        choices["tabpfn"] = SOH_TABPFN, "raw"
    return choices


def fit_candidate(config, x, y, cells, cycles, ids, seed, args, kan):
    if config is None:
        model = CatBoostRegressor(depth=4, iterations=450, learning_rate=0.045, random_seed=seed,
                                   thread_count=BENCHMARK_THREADS, verbose=False, allow_writing_files=False)
        return model.fit(x[ids], y[ids], sample_weight=battery_weights(cells[ids]))
    return fit_model(config, x[ids], y[ids], cells[ids], cycles=cycles[ids], epochs=args.epochs,
                     seed=seed, device=args.device, kan=kan, tabpfn_checkpoint=args.tabpfn_checkpoint)


def select_models(train, nominal, choices, args, author, kan):
    """Refit scaling and sample training rows per fold before blending out-of-fold predictions."""
    train_cells, train_cycles = cell_rows(train)
    y = targets(train, nominal)
    oof = {name: np.full(len(y), np.nan) for name in choices}
    splits = []
    for training, validation in source_folds(train):
        train_names, val_names = [c.cell_id for c in training], [c.cell_id for c in validation]
        train_mask, val_mask = np.isin(train_cells, train_names), np.isin(train_cells, val_names)
        lower, span = source_bounds(training)
        x_fit = build_features(training, lower, span, FEATURE_VIEWS, author)
        x_val = build_features(validation, lower, span, FEATURE_VIEWS, author)
        ids, _ = author.subsample(np.arange(train_mask.sum()), y[train_mask], author.context_cap, args.selection_seed)
        for name, (config, view) in choices.items():
            model = fit_candidate(config, x_fit[view], y[train_mask], train_cells[train_mask], train_cycles[train_mask],
                                  ids, args.selection_seed, args, kan)
            oof[name][val_mask] = predict_model(model, x_val[view])
        splits.append(dict(train_cells=train_names, validation_cells=val_names, context_rows=len(ids)))
    best, weights, objective, validation = rank_source_predictions(train_cells, y, oof)
    return best, weights, objective, validation.sort_values("objective"), splits, y
