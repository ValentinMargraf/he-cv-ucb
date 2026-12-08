"""Fitter helpers for the RRA-UCB / misspec experiments.

Three helpers, each returning a fitted BoTorch SingleTaskGP:

* ``fit_fixed_lengthscale_gp`` — kernel family fixed, ARD lengthscale frozen
  at a constant; outputscale + noise MLE-fit. Shared by RRA-UCB's
  lengthscale-grid pool and by the fixed-misspec baseline variants.
* ``fit_full_mle_gp`` — kernel family fixed, ALL hyperparameters (lengthscale,
  outputscale, noise) MLE-fit with no priors. Used by the kernel-pool
  RRA-UCB variant.
* ``fit_map_gp`` — kernel family fixed, ALL hyperparameters MAP-fit under
  GammaPrior(3.0, 6.0) on lengthscale, GammaPrior(2.0, 0.15) on outputscale,
  GammaPrior(1.1, 0.05) on noise. Used by the kernel-pool RRA-UCB variant.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import MaternKernel, RBFKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import GammaPrior
from torch import Tensor


def _make_base_kernel(name: str, d: int):
    if name == "rbf":
        return RBFKernel(ard_num_dims=d)
    nu = {"matern_0.5": 0.5, "matern_1.5": 1.5, "matern_2.5": 2.5}[name]
    return MaternKernel(nu=nu, ard_num_dims=d)


def fit_fixed_lengthscale_gp(
    X: Tensor,
    Y: Tensor,
    bounds: Tensor,
    ell: float | Sequence[float] | Tensor,
    kernel: str = "matern_2.5",
) -> SingleTaskGP:
    """Fit a SingleTaskGP with ARD lengthscale frozen at ``ell``.

    Args:
        X: ``(n, d)`` training inputs in the unnormalized joint domain.
        Y: ``(n,)`` training targets (1D; will be unsqueezed for BoTorch).
        bounds: ``(2, d)`` joint bounds used by the Normalize transform.
        ell: fixed lengthscale. A scalar is broadcast across all ``d`` ARD
            slots (isotropic); a length-``d`` sequence sets a per-dim value.
        kernel: one of ``matern_0.5``, ``matern_1.5``, ``matern_2.5``, ``rbf``.

    Returns:
        A fitted SingleTaskGP in eval mode. Outputscale + noise were MLE-fit;
        the lengthscale parameter is frozen at ``ell``.
    """
    d = X.shape[-1]
    base = _make_base_kernel(kernel, d)
    with torch.no_grad():
        if isinstance(ell, (int, float)):
            ls = torch.full((1, d), float(ell), dtype=X.dtype, device=X.device)
        else:
            ls = torch.as_tensor(ell, dtype=X.dtype, device=X.device).reshape(1, -1)
            if ls.shape != (1, d):
                raise ValueError(
                    f"ell must be scalar or length-{d}; got shape {tuple(ls.shape)}"
                )
        base.lengthscale = ls
    base.raw_lengthscale.requires_grad_(False)
    scale = ScaleKernel(base)
    scale.register_prior(
        "outputscale_prior",
        GammaPrior(2.0, 0.15),
        lambda m: m.outputscale,
        lambda m, v: m._set_outputscale(v),
    )
    likelihood = GaussianLikelihood(
        noise_prior=GammaPrior(1.1, 0.05),
        noise_constraint=GreaterThan(1e-4),
    )
    model = SingleTaskGP(
        train_X=X,
        train_Y=Y.unsqueeze(-1) if Y.dim() == 1 else Y,
        covar_module=scale,
        likelihood=likelihood,
        input_transform=Normalize(d=d, bounds=bounds),
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    model.eval()
    return model


def fit_fixed_full_gp(
    X: Tensor,
    Y: Tensor,
    bounds: Tensor,
    ell: Sequence[float] | Tensor,
    outputscale: float,
    noise: float,
    kernel: str = "matern_2.5",
) -> SingleTaskGP:
    """Fit a SingleTaskGP with the FULL kernel hyperparameters frozen.

    Unlike :func:`fit_fixed_lengthscale_gp` (which frees outputscale + noise),
    this freezes the ARD lengthscale, the outputscale, AND the noise to the
    supplied values and performs NO marginal-likelihood optimization -- it only
    conditions the exact-GP posterior on ``(X, Y)``. This is the fitter behind
    the transfer-Theta pool: each pool member is a GP whose hyperparameters were
    estimated OFFLINE on a different (source) task and is here merely conditioned
    on the target task's data.

    Args:
        X: ``(n, d)`` training inputs in the unnormalized joint domain.
        Y: ``(n,)`` training targets.
        bounds: ``(2, d)`` joint bounds for the Normalize transform.
        ell: length-``d`` ARD lengthscale (normalized-input space).
        outputscale: fixed signal variance (standardized-output space).
        noise: fixed observation-noise variance (standardized-output space).
        kernel: one of ``matern_0.5``, ``matern_1.5``, ``matern_2.5``, ``rbf``.

    Returns:
        A SingleTaskGP in eval mode with all hyperparameters frozen.
    """
    d = X.shape[-1]
    base = _make_base_kernel(kernel, d)
    with torch.no_grad():
        ls = torch.as_tensor(ell, dtype=X.dtype, device=X.device).reshape(1, -1)
        if ls.shape != (1, d):
            raise ValueError(f"ell must be length-{d}; got shape {tuple(ls.shape)}")
        base.lengthscale = ls
    base.raw_lengthscale.requires_grad_(False)
    scale = ScaleKernel(base)
    with torch.no_grad():
        scale.outputscale = torch.as_tensor(
            float(outputscale), dtype=X.dtype, device=X.device
        )
    scale.raw_outputscale.requires_grad_(False)
    likelihood = GaussianLikelihood(noise_constraint=GreaterThan(1e-4))
    with torch.no_grad():
        likelihood.noise = torch.as_tensor(
            max(float(noise), 1e-4), dtype=X.dtype, device=X.device
        )
    likelihood.raw_noise.requires_grad_(False)
    model = SingleTaskGP(
        train_X=X,
        train_Y=Y.unsqueeze(-1) if Y.dim() == 1 else Y,
        covar_module=scale,
        likelihood=likelihood,
        input_transform=Normalize(d=d, bounds=bounds),
        outcome_transform=Standardize(m=1),
    )
    model.eval()
    return model


def fit_lengthscale_only_mle_gp(
    X: Tensor,
    Y: Tensor,
    bounds: Tensor,
    outputscale: float = 1.0,
    noise: float = 1e-4,
    kernel: str = "matern_2.5",
) -> SingleTaskGP:
    """Fit a SingleTaskGP MLE-fitting ONLY the ARD lengthscale; freeze the
    outputscale (=1) and noise (small) to the supplied values.

    This is the MATCHED-CONVENTION baseline for the credal lengthscale pool.
    A full-MLE GP (:func:`fit_full_mle_gp`) co-fits the noise/outputscale ratio,
    which acts as a regularizer that COMPENSATES for a misspecified lengthscale
    (an oversmoothed ell paired with a well-chosen noise still gives an accurate
    posterior-mean CVaR). Pinning outputscale=1 (Standardize-justified) AND noise
    small removes that compensation channel, so the lengthscale is the ONLY free
    hyperparameter -- the cleanest isolation against the fixed-lengthscale pool,
    which uses the SAME outputscale=1, noise=1e-4 (see rra_ucb.FIXED_OUTPUTSCALE /
    FIXED_NOISE_VAR). Outputs are standardized and inputs normalized for both, so
    the convention is fair (not a handicap).

    Args:
        X: ``(n, d)`` training inputs in the unnormalized joint domain.
        Y: ``(n,)`` training targets.
        bounds: ``(2, d)`` joint bounds for the Normalize input transform.
        outputscale: fixed signal variance (standardized-output space); 1.0.
        noise: fixed observation-noise variance (standardized-output space).
        kernel: one of ``matern_0.5``, ``matern_1.5``, ``matern_2.5``, ``rbf``.

    Returns:
        Fitted SingleTaskGP in eval mode; only the lengthscale was optimized.
    """
    d = X.shape[-1]
    base = _make_base_kernel(kernel, d)          # ARD lengthscale stays FREE
    scale = ScaleKernel(base)
    with torch.no_grad():
        scale.outputscale = torch.as_tensor(
            float(outputscale), dtype=X.dtype, device=X.device
        )
    scale.raw_outputscale.requires_grad_(False)  # freeze outputscale=1
    likelihood = GaussianLikelihood(noise_constraint=GreaterThan(1e-4))
    with torch.no_grad():
        likelihood.noise = torch.as_tensor(
            max(float(noise), 1e-4), dtype=X.dtype, device=X.device
        )
    likelihood.raw_noise.requires_grad_(False)   # freeze noise small
    model = SingleTaskGP(
        train_X=X,
        train_Y=Y.unsqueeze(-1) if Y.dim() == 1 else Y,
        covar_module=scale,
        likelihood=likelihood,
        input_transform=Normalize(d=d, bounds=bounds),
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)                        # optimizes lengthscale only
    model.eval()
    return model


def fit_full_mle_gp(
    X: Tensor,
    Y: Tensor,
    bounds: Tensor,
    kernel: str = "matern_2.5",
) -> SingleTaskGP:
    """Fit a SingleTaskGP with ALL hyperparameters MLE-fit (no priors).

    Kernel family is fixed; lengthscale, outputscale, and noise are all
    learned by maximum (log) likelihood. This is the "honest practitioner"
    fit: pick a kernel family, let MLL choose every continuous knob.

    Args:
        X: ``(n, d)`` training inputs.
        Y: ``(n,)`` training targets.
        bounds: ``(2, d)`` joint bounds for the Normalize input transform.
        kernel: one of ``matern_0.5``, ``matern_1.5``, ``matern_2.5``, ``rbf``.

    Returns:
        Fitted SingleTaskGP in eval mode.
    """
    d = X.shape[-1]
    base = _make_base_kernel(kernel, d)
    scale = ScaleKernel(base)
    likelihood = GaussianLikelihood(noise_constraint=GreaterThan(1e-4))
    model = SingleTaskGP(
        train_X=X,
        train_Y=Y.unsqueeze(-1) if Y.dim() == 1 else Y,
        covar_module=scale,
        likelihood=likelihood,
        input_transform=Normalize(d=d, bounds=bounds),
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    model.eval()
    return model


def fit_map_gp(
    X: Tensor,
    Y: Tensor,
    bounds: Tensor,
    kernel: str = "matern_2.5",
) -> SingleTaskGP:
    """Fit a SingleTaskGP with all hyperparameters MAP-fit under Gamma priors.

    Same as :func:`fit_full_mle_gp` but with GammaPrior(3.0, 6.0) on the ARD
    lengthscale, GammaPrior(2.0, 0.15) on the outputscale, and
    GammaPrior(1.1, 0.05) on the noise variance. The priors regularize the
    fit toward physically plausible values when training data is sparse.

    Args:
        X: ``(n, d)`` training inputs.
        Y: ``(n,)`` training targets.
        bounds: ``(2, d)`` joint bounds for the Normalize input transform.
        kernel: one of ``matern_0.5``, ``matern_1.5``, ``matern_2.5``, ``rbf``.

    Returns:
        Fitted SingleTaskGP in eval mode.
    """
    d = X.shape[-1]
    base = _make_base_kernel(kernel, d)
    base.register_prior(
        "lengthscale_prior",
        GammaPrior(3.0, 6.0),
        lambda m: m.lengthscale,
        lambda m, v: m._set_lengthscale(v),
    )
    scale = ScaleKernel(base)
    scale.register_prior(
        "outputscale_prior",
        GammaPrior(2.0, 0.15),
        lambda m: m.outputscale,
        lambda m, v: m._set_outputscale(v),
    )
    likelihood = GaussianLikelihood(
        noise_prior=GammaPrior(1.1, 0.05),
        noise_constraint=GreaterThan(1e-4),
    )
    model = SingleTaskGP(
        train_X=X,
        train_Y=Y.unsqueeze(-1) if Y.dim() == 1 else Y,
        covar_module=scale,
        likelihood=likelihood,
        input_transform=Normalize(d=d, bounds=bounds),
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    model.eval()
    return model


def _matern_factor(kernel: str, ard: int, dims: Sequence[int]):
    """One ARD kernel factor over a subset of input dimensions (``active_dims``)."""
    active = tuple(int(i) for i in dims)
    if kernel == "rbf":
        return RBFKernel(ard_num_dims=ard, active_dims=active)
    nu = {"matern_0.5": 0.5, "matern_1.5": 1.5, "matern_2.5": 2.5}[kernel]
    return MaternKernel(nu=nu, ard_num_dims=ard, active_dims=active)


def fit_map_lx_fixed_lw(
    X: Tensor,
    Y: Tensor,
    bounds: Tensor,
    ell_w: float,
    d_w: int,
    kernel: str = "matern_2.5",
) -> SingleTaskGP:
    """Hybrid "profile-credal" member: FREEZE the env lengthscale, MAP-fit ell_x.

    Separable product kernel ``k = k_x(x; ell_x) * k_w(w; ell_w)`` on the
    Normalize-d joint input. The env factor ``k_w`` has its ARD lengthscale pinned
    to ``ell_w`` (normalized units, matching the fixed-pool convention) with
    ``requires_grad=False``, so ``fit_gpytorch_mll`` optimizes ONLY the design
    lengthscale ``ell_x``, the outputscale, and the noise -- under the SAME
    ``GammaPrior(3,6)/(2,0.15)/(1.1,0.05)`` MAP priors as :func:`fit_map_gp`.

    The pool proposer re-calls this fitter every BO iteration on the full history,
    so ``ell_x`` adapts online (like MAP) while the tail smoothness stays fixed at
    the credal-bracket value ``ell_w``. One member per bracket value; the credal
    set / robust recommendation lives purely on the env axis.

    Args:
        X: ``(n, d)`` joint inputs (unnormalized); ``d = d_x + d_w``.
        Y: ``(n,)`` targets.
        bounds: ``(2, d)`` joint bounds for the Normalize transform.
        ell_w: fixed env lengthscale (normalized units), tied across all d_w axes.
        d_w: number of trailing environment dimensions.
        kernel: ``matern_0.5|1.5|2.5`` or ``rbf``.
    """
    d = X.shape[-1]
    d_x = d - d_w
    if d_x < 1:
        raise ValueError(f"d_w={d_w} leaves no design dims (d={d})")
    k_x = _matern_factor(kernel, d_x, range(0, d_x))
    k_w = _matern_factor(kernel, d_w, range(d_x, d))
    # MAP prior on the (free) design lengthscale, mirroring fit_map_gp.
    k_x.register_prior(
        "lengthscale_prior",
        GammaPrior(3.0, 6.0),
        lambda m: m.lengthscale,
        lambda m, v: m._set_lengthscale(v),
    )
    # Freeze the env lengthscale at the bracket value.
    with torch.no_grad():
        k_w.lengthscale = torch.as_tensor(
            float(ell_w), dtype=X.dtype, device=X.device
        )
    k_w.raw_lengthscale.requires_grad_(False)
    scale = ScaleKernel(k_x * k_w)
    scale.register_prior(
        "outputscale_prior",
        GammaPrior(2.0, 0.15),
        lambda m: m.outputscale,
        lambda m, v: m._set_outputscale(v),
    )
    likelihood = GaussianLikelihood(
        noise_prior=GammaPrior(1.1, 0.05),
        noise_constraint=GreaterThan(1e-4),
    )
    model = SingleTaskGP(
        train_X=X,
        train_Y=Y.unsqueeze(-1) if Y.dim() == 1 else Y,
        covar_module=scale,
        likelihood=likelihood,
        input_transform=Normalize(d=d, bounds=bounds),
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    model.eval()
    return model
