"""Online charge-phase balance and an effective single-exponential CV relaxation time."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer

from soh.peng.data import early_reference_delta, targets, training_context
from soh.peng.history import ema


NAMES = ("partition_spline", "relaxation_spline", "relaxation_histgb")
PHASE_COLUMNS = ("CC Q", "CV Q", "CC charge time", "CV charge time",
                 "current mean", "current std", "voltage mean",
                 "voltage std", "voltage slope", "current slope")


def relaxation_index(mean, std):
    """Return bounded T/tau for a uniform sample of I(t) = I0 * exp(-t/tau)."""
    u = np.geomspace(.01, 250., 512)
    squared_cv = (u / 2) / np.tanh(u / 2) - 1
    ratio = np.abs(std) / np.maximum(np.abs(mean), 1e-8)
    return np.interp(np.minimum(ratio, 20.) ** 2, squared_cv, u)


def design(cell, columns, nominal, include_relaxation):
    """Use only the current and earlier published charge summaries of this battery."""
    idx = [columns.index(name) for name in PHASE_COLUMNS]
    qcc, qcv, tcc, tcv, mean_i, std_i, mean_v, std_v, slope_v, slope_i = cell.X[:, idx].T
    qcc, qcv = np.abs(qcc), np.abs(qcv)
    tcc, tcv = np.maximum(np.abs(tcc), 1.), np.maximum(np.abs(tcv), 1.)
    charge = qcc + qcv
    signals = [charge / nominal, qcc / nominal, qcv / nominal,
               qcv / np.maximum(charge, 1e-8), tcv / (tcc + tcv),
               np.log1p(tcc), np.log1p(tcv), 3600*qcc/tcc/nominal, 3600*qcv/tcv/nominal,
               mean_i / nominal, std_i / nominal, mean_v, std_v, tcc*slope_v, tcv*slope_i/nominal]
    if include_relaxation:
        u = relaxation_index(mean_i, std_i)
        signals.extend([np.log1p(u), np.log1p(tcv / u)])
    x = np.column_stack(signals)
    smoothed = ema(x, 12)
    return np.column_stack((x, early_reference_delta(smoothed), x - smoothed))


def assemble(source, query, features, nominal, indices, relaxation):
    x = np.concatenate([design(c, features, nominal, relaxation) for c in source])[indices]
    q = np.concatenate([design(c, features, nominal, relaxation) for c in query])
    # Winsorize and scale each engineered feature on the sampled source context.
    low, high = np.quantile(x, [.01, .99], axis=0)
    keep = high - low > 1e-10
    if not keep.any():
        return np.zeros((len(x), 1)), np.zeros((len(q), 1))
    return tuple(np.clip((a[:, keep] - low[keep]) / (high-low)[keep], 0., 1.) for a in (x, q))


def predictions(source, query, api, seed, manifest, nominal, wanted=NAMES):
    if {cell.cell_id for cell in source}.intersection(cell.cell_id for cell in query):
        raise ValueError("Charge partition requires disjoint source and query batteries")
    wanted = set(wanted)
    if wanted.difference(NAMES):
        raise ValueError(f"Unknown charge-partition candidates: {wanted.difference(NAMES)}")
    result = {}
    y = targets(source, nominal)
    indices, _ = training_context(api, y, seed, manifest)
    train_y = y[indices]
    for relaxation, names in ((False, NAMES[:1]), (True, NAMES[1:])):
        active = wanted.intersection(names)
        if not active:
            continue
        x, q = assemble(source, query, api.data.FEATURE_COLS, nominal, indices, relaxation)
        for name in sorted(active):
            if name.endswith("_spline"):
                transform = SplineTransformer(degree=2, n_knots=5, include_bias=False)
                coef = Ridge(alpha=2.).fit(transform.fit_transform(x), train_y)
                result[name] = np.concatenate([coef.predict(transform.transform(block))
                                               for block in np.array_split(q, max(1, (len(q)+2047)//2048))])
            else:
                model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15,
                                                      min_samples_leaf=15, l2_regularization=2.,
                                                      early_stopping=False, random_state=seed)
                result[name] = model.fit(x, train_y).predict(q)
    return result
