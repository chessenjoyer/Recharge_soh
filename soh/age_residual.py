"""Spline trend in cycle age with a residual model for charge measurements."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from soh.cycle_data import InputScaler
from soh.soh_models import battery_weights


def _age(x):
    # Square-root spacing gives the spline more resolution in early cycles.
    age = x[:, -1]  # cycle index / 200
    if not np.isfinite(age).all() or (age < 0).any():
        raise ValueError("Expected finite non-negative absolute cycle ages")
    return np.sqrt(age).astype(float).reshape(-1, 1)


def _trend(age, y, cells):
    model = make_pipeline(SplineTransformer(n_knots=5, degree=2, include_bias=False,
                                            extrapolation="constant"), Ridge(alpha=1.))
    return model.fit(age, y, ridge__sample_weight=battery_weights(cells))


def predict_age_residual(x, y, cells, query):
    """Fit the sensor correction to out-of-fold residuals from the age spline."""
    valid = np.isfinite(y) & (y > 0)
    if len(np.unique(cells[valid])) < 3:
        raise ValueError("Three labelled training cells are needed to cross-fit residuals")
    scaler = InputScaler.fit(x, "online")
    x, y, cells = x[valid], y[valid], cells[valid]
    age = _age(x)
    age_oof = np.empty(len(y))
    for train, held in GroupKFold(3).split(age, groups=cells):
        age_oof[held] = _trend(age[train], y[train], cells[train]).predict(age[held])
    forest = HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=15, max_bins=63,
                                           min_samples_leaf=25, l2_regularization=1.,
                                           early_stopping=False, random_state=42)
    forest.fit(scaler.transform(x), y - age_oof, sample_weight=battery_weights(cells))
    prior = _trend(age, y, cells).predict(_age(query))
    return prior + forest.predict(scaler.transform(query))
