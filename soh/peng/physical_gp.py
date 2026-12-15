"""Use the constrained exposure model as the GP mean, and fit a charge/drift residual."""

from soh.peng import additive_gp, exposure


NAME = "physical_mean_gp"


def exposure_prior(source, query, idx, y, seed):
    train, test, cell_ids = exposure.design_matrices(source, query, idx, seed)
    coef = exposure.fit_coefficients(train, y, cell_ids)
    return train @ coef, test @ coef


def predictions(source, query, api, seed, manifest, nominal, names):
    if NAME not in names:
        return {}
    return {NAME: additive_gp.posterior(source, query, api, seed, manifest, nominal, exposure_prior)}
