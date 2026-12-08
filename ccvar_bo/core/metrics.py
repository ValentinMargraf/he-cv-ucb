"""Inference-regret metric and posterior CVaR recommendation."""
from __future__ import annotations

import torch
from botorch.models.gp_regression import SingleTaskGP
from botorch.optim.optimize import optimize_acqf
from torch import Tensor
from torch.quasirandom import SobolEngine

from ccvar_bo.core.cvar import cvar_empirical
from ccvar_bo.problems.base import CVaRProblem


def _posterior_cvar_on_atoms(
    model: SingleTaskGP,
    X_design: Tensor,
    W_atoms: Tensor,
    alpha: float,
) -> Tensor:
    """Compute empirical CVaR of the posterior mean over the atom set.

    For each row of ``X_design``, broadcasts ``W_atoms`` to form ``(n, M, d)``
    joint inputs, evaluates the posterior mean, and returns the empirical
    alpha-CVaR over the M atoms.
    """
    d_x = X_design.shape[-1]
    d_w = W_atoms.shape[-1]
    n = X_design.shape[0]
    M = W_atoms.shape[0]
    x_rep = X_design.unsqueeze(1).expand(n, M, d_x)
    w_rep = W_atoms.unsqueeze(0).expand(n, M, d_w)
    X_joint = torch.cat([x_rep, w_rep], dim=-1)
    posterior = model.posterior(X_joint)
    mu = posterior.mean.reshape(n, M)
    return cvar_empirical(mu, alpha)


def posterior_cvar_recommendation(
    model: SingleTaskGP,
    problem: CVaRProblem,
    alpha: float,
    train_X: Tensor | None = None,
    num_sobol: int = 256,
    num_restarts: int = 5,
    raw_samples: int = 128,
) -> Tensor:
    """Return ``x_hat`` minimizing the posterior-CVaR estimate.

    When ``train_X`` is provided (i.e. the BO loop's acquired joint inputs),
    we restrict the recommender's search to the *design components* of the
    acquired points. This matches Nguyen+2021's ``find_max_in_set`` rule
    (``run_cvar_UCB_discrete.py`` line 612) and avoids the GP plug-in
    CVaR's boundary-extrapolation pathology: at unexplored ``x`` the GP
    reverts to its prior (data mean) and CVaR collapses to that mean,
    which is often well below the true CVaR floor and creates spurious
    incumbents. Restricting to acquired points uses the GP only where it
    has data right at that ``x``, so the plug-in estimate is reliable.

    Backward-compat: if ``train_X`` is ``None`` the old continuous Sobol+L-BFGS
    behaviour is used (kept for tests / external callers that haven't been
    updated). The default code path (via ``default_recommender``) now passes
    ``train_X``.
    """
    d_x = problem.d_x
    W_atoms = problem.W_atoms

    if train_X is not None:
        # Nguyen-style: restrict to design components of acquired joint inputs.
        # train_X has shape (n, d) = (n, d_x + d_w); we want X_design = (n, d_x).
        X_design = train_X[:, :d_x].to(dtype=problem.dtype, device=problem.device)
        with torch.no_grad():
            cvar_at_acq = _posterior_cvar_on_atoms(model, X_design, W_atoms, alpha)
        best = int(torch.argmin(cvar_at_acq).item())
        return X_design[best].view(d_x)

    # ---- legacy continuous-domain fallback (Sobol scan + L-BFGS) ---------
    bounds = problem.bounds_design
    engine = SobolEngine(dimension=d_x, scramble=True, seed=1234)
    u = engine.draw(num_sobol, dtype=problem.dtype).to(problem.device)
    lo, hi = bounds[0], bounds[1]
    X_grid = lo + u * (hi - lo)
    with torch.no_grad():
        cvar_grid = _posterior_cvar_on_atoms(model, X_grid, W_atoms, alpha)
    best_idx = int(torch.argmin(cvar_grid).item())
    x_hat = X_grid[best_idx : best_idx + 1].clone()

    class _NegPosteriorCVaR(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.X_pending = None

        def set_X_pending(self, X_pending: Tensor | None) -> None:
            self.X_pending = X_pending

        def forward(self, X: Tensor) -> Tensor:
            b = X.shape[0]
            x = X.view(b, d_x)
            cvar = _posterior_cvar_on_atoms(model, x, W_atoms, alpha)
            return -cvar

    acqf = _NegPosteriorCVaR()
    try:
        x_opt, _ = optimize_acqf(
            acq_function=acqf,
            bounds=bounds,
            q=1,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            options={"batch_limit": 1, "maxiter": 50},
        )
        with torch.no_grad():
            x_opt = x_opt.view(1, d_x)
            cand = torch.cat([x_hat, x_opt], dim=0)
            cvar_cand = _posterior_cvar_on_atoms(model, cand, W_atoms, alpha)
        best = int(torch.argmin(cvar_cand).item())
        x_hat = cand[best : best + 1].clone()
    except Exception:
        pass
    return x_hat.view(d_x)


def inference_regret(
    x_hat: Tensor,
    true_cvar_oracle: float,
    problem: CVaRProblem,
    alpha: float,
    n_w: int = 100_000,
) -> float:
    """Compute ``true_CVaR(x_hat) - true_CVaR(x*)`` for a single recommendation."""
    x_hat = x_hat.view(1, problem.d_x)
    true_at_xhat = problem.true_cvar(x_hat, alpha=alpha, n_w=n_w).item()
    return float(true_at_xhat - true_cvar_oracle)
