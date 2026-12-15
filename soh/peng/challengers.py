"""Tabular and kernel regressors for SoH estimation on Peng's held-out cells."""

from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import numpy as np
import pandas as pd

from soh.peng.data import context_features


FOLLOWUP_GROUPS = ("XJTU-2C", "XJTU-RW", "XJTU-3C", "TJU-1", "MIT")


def local_pls(x, y, q, dim):
    # Learn a low-dimensional distance from training charges, then fit a local linear response.
    pls = PLSRegression(n_components=dim).fit(x, y)
    z, u = pls.transform(x), pls.transform(q)
    scale = np.maximum(z.std(axis=0), 1e-8)
    z, u = z / scale, u / scale
    nn = NearestNeighbors(n_neighbors=min(96, len(z))).fit(z)
    chunks = []
    for start in range(0, len(u), 256):
        rows = u[start:start+256]
        dist, idx = nn.kneighbors(rows)
        weight = np.exp(-2 * (dist / np.maximum(dist[:, -1:], 1e-8))**2)
        delta = z[idx] - rows[:, None, :]
        design = np.concatenate([np.ones((*idx.shape, 1)), delta], axis=2)
        trans = (design * weight[:, :, None]).transpose(0, 2, 1)
        ridge = np.diag([1e-8] + [.25] * dim)
        coef = np.linalg.solve(trans @ design + ridge, trans @ y[idx, None])
        chunks.append(coef[:, 0, 0])
    return np.concatenate(chunks)


def pls_linear_tree(x, y, query, seed):
    """Boost small trees with linear leaves on supervised charge-history components."""
    from lightgbm import LGBMRegressor

    pls = PLSRegression(n_components=min(6, x.shape[1], len(y) - 1)).fit(x, y)
    model = LGBMRegressor(linear_tree=True, linear_lambda=5.0, num_leaves=7,
                          n_estimators=120, learning_rate=0.04, min_child_samples=55,
                          max_bin=63, deterministic=True, force_col_wise=True,
                          random_state=seed, n_jobs=2, verbosity=-1)
    columns = [f"pls_{i}" for i in range(pls.n_components)]
    train = pd.DataFrame(pls.transform(x), columns=columns)
    test = pd.DataFrame(pls.transform(query), columns=columns)
    return model.fit(train, y).predict(test)


def matern_trend(x, y, query):
    """Fit a global Ridge trend and a Matern-3/2 residual in source-only PLS coordinates."""
    pls = PLSRegression(n_components=min(6, x.shape[1], len(y) - 1)).fit(x, y)
    z = pls.transform(x)
    scale = np.maximum(z.std(axis=0), 1e-8)
    z = z / scale
    q = pls.transform(query) / scale
    ridge = Ridge(alpha=2.).fit(z, y)
    length = max(np.median(pdist(z)) / 2, 1e-6)

    def kernel(rows):
        d = np.sqrt(3.) * cdist(rows, z) / length
        return (1. + d) * np.exp(-d)

    gram = kernel(z)
    gram.flat[::len(gram) + 1] += .03
    alpha = cho_solve(cho_factor(gram), y - ridge.predict(z))
    prediction = ridge.predict(q)
    for start in range(0, len(q), 512):
        part = slice(start, start + 512)
        prediction[part] += kernel(q[part]) @ alpha
    return prediction


KERNEL_MODELS = ("kernel_raw", "kernel_history")
MODEL_VIEWS = {
    "svr_raw": "raw", "svr_first": "srl", "svr_median5": "median5",
    "pls_linear_tree": "history", "pls_matern": "history",
    "gbdt_raw": "raw", "gbdt_srl": "srl", "gbdt_history": "history",
    "extra_history": "history", "local_pls4": "history", "local_pls8": "history",
    "kernel_raw": "raw", "kernel_history": "history",
}


def radial_pls(x, y, query):
    """Fit a linear trend and radial basis functions in training-only PLS coordinates."""
    pls = PLSRegression(n_components=6).fit(x, y)
    z = pls.transform(x)
    scale = np.maximum(z.std(axis=0), 1e-8)
    z = z / scale
    center_ids = np.random.default_rng(42).choice(len(y), min(len(y), 192), replace=False)
    centers = z[center_ids]

    def design(u):
        distance = cdist(u, centers, metric="sqeuclidean")
        return np.column_stack([u, np.exp(-distance / 3), np.exp(-distance / 12)])

    model = Ridge(alpha=.12).fit(design(z), y)
    return model.predict(design(pls.transform(query) / scale))


def new_predictions(source, query, api, seed, context, nominal, names):
    """Fit the named regressors on source cells and predict SoH for the query cells."""
    models = sorted(set(names).intersection(MODEL_VIEWS))
    if not models:
        return {}
    views = {MODEL_VIEWS[name] for name in models}
    train, y, heldout = context_features(source, query, api, seed, context, nominal, views)
    predictions = {}
    for name in models:
        view = MODEL_VIEWS[name]
        x, q = train[view], heldout[view]
        if name.startswith("gbdt_"):
            values = api.models["gbdt"](x, y, q, seed)
        elif name == "extra_history":
            model = ExtraTreesRegressor(n_estimators=120, min_samples_leaf=3, max_features=.8,
                                        n_jobs=2, random_state=seed)
            values = model.fit(x, y).predict(q)
        elif name.startswith("svr_"):
            model = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10., epsilon=.001, gamma="scale"))
            values = model.fit(x, y).predict(q)
        elif name == "pls_matern":
            values = matern_trend(x, y, q)
        elif name == "pls_linear_tree":
            values = pls_linear_tree(x, y, q, seed)
        elif name in KERNEL_MODELS:
            values = radial_pls(x, y, q)
        else:
            values = local_pls(x, y, q, int(name[-1]))
        predictions[name] = values
    return predictions
