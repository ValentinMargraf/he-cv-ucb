"""FITTERS: method name -> GP fitter, consulted by the BO loop before its default fitter.

The from-scratch single-task baselines of RQ4 fit all kernel hyperparameters
(ARD lengthscales, outputscale, noise) by maximum marginal likelihood (ML-II,
no priors) on a Matern-5/2 kernel. Every other method uses the loop's default fitter.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

from torch import Tensor

from ccvar_bo.core.misspec_gp import fit_full_mle_gp

Fitter = Callable[[Tensor, Tensor, Tensor], object]

FITTERS: dict[str, Fitter] = {
    "rho_ucb_mle": partial(fit_full_mle_gp, kernel="matern_2.5"),
    "rho_ts_mle": partial(fit_full_mle_gp, kernel="matern_2.5"),
}
