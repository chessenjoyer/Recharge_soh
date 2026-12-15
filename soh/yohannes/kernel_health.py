"""Estimate cycle SoH from a population ageing curve and charge-feature residuals."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import rbf_kernel


@dataclass(frozen=True)
class KernelSettings:
    trend: bool
    length_scale: float


class ChargeKernel:
    """The trend can only decrease. Charge features can explain reversible changes."""

    def __init__(self, settings, seed=42):
        self.settings = settings
        self.seed = seed

    def fit(self, features, cycles, cells, target):
        groups, index, counts = np.unique(cells, return_inverse=True, return_counts=True)
        weights = len(index) / (len(groups) * counts[index])
        self.trend_ = None
        residual = np.asarray(target, dtype=float)
        if self.settings.trend:
            self.trend_ = IsotonicRegression(increasing=False, out_of_bounds="clip")
            trend = self.trend_.fit_transform(cycles, target, sample_weight=weights)
            residual = residual - trend

        # Sample representative charges from training batteries with equal cell mass.
        rng = np.random.default_rng(self.seed)
        ids = rng.choice(len(index), min(96, len(index)), replace=False, p=weights / weights.sum())
        self.centres_ = np.asarray(features[ids], dtype=float)
        distances = pdist(self.centres_, "sqeuclidean")
        positive = distances[distances > 0]
        scale = np.median(positive) if len(positive) else 1.0
        self.gamma_ = 1 / (2 * scale * self.settings.length_scale**2)
        self.ridge_ = Ridge(alpha=0.1).fit(self._basis(features), residual, sample_weight=weights)
        return self

    def _basis(self, features):
        return rbf_kernel(features, self.centres_, gamma=self.gamma_)

    def predict(self, features, cycles):
        residual = self.ridge_.predict(self._basis(features))
        if self.trend_ is None:
            return residual
        return self.trend_.predict(cycles) + residual


def predict_split(settings, features, metadata, partition):
    train, other = metadata["train"], metadata[partition]
    # build_split puts the scaled cycle counter last. The kernel uses charge features only.
    model = ChargeKernel(settings).fit(features["train"][:, :-1], train.cycle, train.cell, train.target)
    return model.predict(features[partition][:, :-1], other.cycle)
