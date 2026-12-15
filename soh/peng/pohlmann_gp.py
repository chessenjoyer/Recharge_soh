"""Pohlmann et al.'s RBF-ARD + rational-quadratic kernel on Peng inputs (doi:10.1016/j.est.2024.111649)."""
import numpy as np
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, RationalQuadratic, WhiteKernel
from sklearn.preprocessing import StandardScaler

from soh.peng.data import context_features


NAME = "pohlmann_gp"


def optimize_kernel(objective, initial, bounds):
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 20})
    return fit.x, fit.fun


def predictions(source, query, api, seed, manifest, nominal, names):
    if NAME not in names:
        return {}
    train, y, heldout = context_features(source, query, api, seed, manifest, nominal, ("history",))
    scaler = StandardScaler().fit(train["history"])
    pca = PCA(n_components=6, whiten=True, svd_solver="full")
    x = pca.fit_transform(scaler.transform(train["history"]))
    q = pca.transform(scaler.transform(heldout["history"]))

    # Estimate kernel length scales and observation noise on sampled source labels.
    sample = np.random.default_rng(seed).choice(len(y), min(256, len(y)), replace=False)
    rbf = RBF(np.full(x.shape[1], 2.), length_scale_bounds=(.1, 100.))
    rq = RationalQuadratic(length_scale=2., alpha=1., length_scale_bounds=(.1, 100.), alpha_bounds=(.1, 10.))
    kernel = rbf + rq + WhiteKernel(.01, noise_level_bounds=(1e-4, .5))
    tuned = GaussianProcessRegressor(kernel=kernel, optimizer=optimize_kernel, normalize_y=True)
    tuned.fit(x[sample], y[sample])
    model = GaussianProcessRegressor(kernel=tuned.kernel_, optimizer=None, normalize_y=True).fit(x, y)
    forecast = np.concatenate([model.predict(q[i:i + 512]) for i in range(0, len(q), 512)])
    return {NAME: forecast}
