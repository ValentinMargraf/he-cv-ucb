"""rho-TS: Thompson sampling for CVaR-aware BO (Nguyen+2021), faithful port.

Per BO iteration: draw ONE differentiable posterior-function sample (RFF / Matheron
path), then CONTINUOUSLY optimize the design x to minimize that sample's right-tail
CVaR over the problem's W-atoms (the original BayesOpt-LV ``run_cvar_TS_discrete``
draws an RFF sample and gradient-optimizes x via ``maximize_in_session``; here we
use botorch ``draw_matheron_paths`` + ``optimize_acqf`` -- continuous x, NOT a Sobol
grid). The context w is then chosen by the SAME lacing-value rule CV-UCB uses
(``rho_ucb.lacing_atom``), exactly as the original shares one lacing rule between
CV-UCB and CV-TS.

Note on convention: the Matheron path returns values in the GP's original
(un-standardized) output space, and Standardize is a monotone affine map, so
``argmin_x CVaR`` is unaffected by it.
"""
from __future__ import annotations

import math

import torch
from botorch.models.gp_regression import SingleTaskGP
from botorch.optim.optimize import optimize_acqf
from botorch.sampling.pathwise import draw_matheron_paths
from torch import Tensor

from ccvar_bo.baselines.rho_ucb import lacing_atom
from ccvar_bo.core.cvar import cvar_empirical
from ccvar_bo.problems.base import CVaRProblem


def propose_rho_ts(
    model: SingleTaskGP,
    problem: CVaRProblem,
    train_X: Tensor,
    train_Y: Tensor,
    alpha: float,
    beta: float = 3.0,
    num_restarts: int = 5,
    raw_samples: int = 128,
) -> Tensor:
    """Pick the next (x, w) pair via faithful CV-TS.

    x: continuously optimize an RFF/Matheron posterior-sample's right-tail CVaR.
    w: the SAME lacing-value rule CV-UCB uses (``beta`` const 3, matching rho_ucb).
    ``num_restarts``/``raw_samples`` match rho_ucb so both continuously optimize the
    design over an identical-budget multi-start (no continuous-vs-grid confound).
    """
    del train_X, train_Y
    d_x = problem.d_x
    d_w = problem.d_w
    W_atoms = problem.W_atoms
    M = W_atoms.shape[0]
    k = max(1, math.ceil((1.0 - alpha) * M))

    # ONE Thompson sample (a differentiable posterior-function draw), fixed across
    # the whole design optimization below.
    path = draw_matheron_paths(model, sample_shape=torch.Size([1]))

    class _NegSampledCVaR(torch.nn.Module):
        """optimize_acqf maximizes; we minimize the sampled right-tail CVaR, so
        return its negative. Evaluates the FIXED path at (x, w_atom) for all atoms."""

        def __init__(self) -> None:
            super().__init__()
            self.X_pending = None

        def set_X_pending(self, X_pending=None) -> None:  # noqa: D401
            self.X_pending = X_pending

        def forward(self, X: Tensor) -> Tensor:
            # X: (b, q=1, d_x)
            x = X[:, 0, :]                                   # (b, d_x)
            b = x.shape[0]
            x_rep = x.unsqueeze(1).expand(b, M, d_x)
            w_rep = W_atoms.unsqueeze(0).expand(b, M, d_w)
            joint = torch.cat([x_rep, w_rep], dim=-1)       # (b, M, d)
            f = path(joint)                                 # (b, M) sampled f
            cvar = cvar_empirical(f, alpha)                 # (b,) ACTIVE risk
            return -cvar                                    # (b,)

    cand, _ = optimize_acqf(
        acq_function=_NegSampledCVaR(),
        bounds=problem.bounds_design,
        q=1,
        num_restarts=num_restarts,
        raw_samples=raw_samples,
        options={"batch_limit": 1, "maxiter": 200},
    )
    x_design = cand.view(1, d_x)

    # Context selection: the SAME lacing-value rule CV-UCB uses (faithful to the
    # original CV-TS, which reuses CV-UCB's lacing for w).
    picked = lacing_atom(model, x_design, W_atoms, beta, k)
    return torch.cat([x_design[0], W_atoms[picked]], dim=-1).view(1, problem.d)
