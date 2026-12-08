"""Shared transfer-pool primitives: the ExpertTheta hyperparameter bundle and a
modern-prior offline GP fitter. Used by every transfer-sourced CVaR problem
(microgrid sites, warfarin ancestry cohorts). transfer_ucb is duck-typed on the
ExpertTheta attributes, so this is the single source of truth for the type."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class ExpertTheta:
    name: str
    ls: Tensor          # (d,) ARD lengthscales in normalized [0,1]^d space
    outputscale: float
    noise: float
    kernel: str = "matern_2.5"


def _covar_with_dim_scaled_prior(kernel: str, d: int):
    """Bare ARD kernel (outputscale pinned at 1) with botorch's dimension-scaled
    LogNormal lengthscale prior. matern_2.5 / rbf use botorch's helper directly;
    matern_1.5 is built manually (the helper exposes only use_rbf_kernel, no nu)
    but REUSES the helper's exact lengthscale prior so all families are
    prior-comparable."""
    from botorch.models.utils.gpytorch_modules import (
        get_covar_module_with_dim_scaled_prior,
    )

    if kernel in ("matern_2.5", "rbf"):
        return get_covar_module_with_dim_scaled_prior(
            ard_num_dims=d, use_rbf_kernel=(kernel == "rbf"))
    if kernel == "matern_1.5":
        from gpytorch.constraints import GreaterThan
        from gpytorch.kernels import MaternKernel
        ref = get_covar_module_with_dim_scaled_prior(
            ard_num_dims=d, use_rbf_kernel=False)          # matern_2.5 reference
        # named_priors() yields 5-tuples (name, module, prior, param_closure,
        # setting_closure) on this gpytorch version -- not (name, prior) pairs --
        # so build the lookup dict by explicit unpacking rather than dict(...).
        prior = {n: p for n, _, p, _, _ in ref.named_priors()}["lengthscale_prior"]
        # botorch's get_covar_module_with_dim_scaled_prior pairs this prior with
        # a GreaterThan(0.025, initial_value=prior.mode) lengthscale constraint
        # (numerical floor + init at the prior mode). Reconstruct that pairing
        # here so matern_1.5 is init- and floor-comparable with matern_2.5/rbf,
        # not just prior-comparable.
        constraint = GreaterThan(2.5e-2, transform=None, initial_value=prior.mode)
        return MaternKernel(nu=1.5, ard_num_dims=d, lengthscale_prior=prior,
                            lengthscale_constraint=constraint)
    raise ValueError(f"unknown kernel {kernel!r}")


def fit_expert_theta(
    Z: Tensor, y: Tensor, d: int, *, name: str, ls_min: float = 0.0,
    kernel: str = "matern_2.5",
) -> ExpertTheta:
    """Fit ONE offline source expert with BoTorch's modern default prior scheme.

    Matern-2.5 (default; matern_1.5/rbf also supported via `kernel`) with a
    dimension-scaled LogNormal lengthscale prior, outputscale FIXED at 1 (bare
    kernel, no ScaleKernel -- botorch >=0.12 default), LogNormal noise. Only
    (lengthscale, noise) are transferred; scale is pinned so no wide-band member
    can monopolize the credal selection. ls clamped at ls_min.
    """
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Normalize, Standardize
    from botorch.models.utils.gpytorch_modules import (
        get_gaussian_likelihood_with_lognormal_prior,
    )
    from gpytorch.mlls import ExactMarginalLogLikelihood

    Z_t = Z.to(dtype=torch.double)
    y_t = y.to(dtype=torch.double).view(-1, 1)
    bounds = torch.stack([torch.zeros(d, dtype=torch.double),
                          torch.ones(d, dtype=torch.double)])
    covar = _covar_with_dim_scaled_prior(kernel, d)     # bare kernel, os fixed=1
    lik = get_gaussian_likelihood_with_lognormal_prior()
    model = SingleTaskGP(Z_t, y_t, covar_module=covar, likelihood=lik,
                         input_transform=Normalize(d=d, bounds=bounds),
                         outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    ls = model.covar_module.lengthscale.detach().view(-1).clone().clamp_min(ls_min)
    noise = float(model.likelihood.noise.detach().view(()).item())
    return ExpertTheta(name, ls, 1.0, noise, kernel=kernel)
