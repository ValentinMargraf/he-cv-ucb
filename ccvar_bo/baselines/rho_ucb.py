"""rho-UCB acquisition (Nguyen+2021), right-tail / minimization convention.

Faithful port of the CV-UCB algorithm in https://github.com/qphong/BayesOpt-LV
(``run_cvar_UCB_discrete.py``). At each BO step:

  1. Pick the next design x_t by minimizing the LCB on the right-tail CVaR:

        LCB_CVaR(x) = (1/k) * sum_{j in top-k of (mu - beta*sigma)} (mu_j - beta*sigma_j)

     where k = ceil((1 - alpha) * M) and the per-atom mean / std are the GP's
     analytic posterior moments at (x, w_atom_j). We MINIMIZE this LCB (Nguyen
     maximizes the symmetric UCB in their max-robust convention); ``optimize_acqf``
     maximizes its argument so the acquisition wrapper returns the negative.

  2. At x_t, pick the next context w_t by Nguyen's "max-uncertainty CVaR-tail-slot"
     rule: find the rank in the sorted tail where the UCB-tail and LCB-tail are
     most separated, then sample uniformly at random from the set of atoms whose
     per-atom CI [mu - beta*sigma, mu + beta*sigma] BRACKETS that max-uncertainty
     f-interval. The random tie-break is what supplies the stochasticity that
     prevents the loop from collapsing to a small set of (x, w_atom) duplicates.
"""
from __future__ import annotations

import math

import torch
from botorch.models.gp_regression import SingleTaskGP
from botorch.optim.optimize import optimize_acqf
from torch import Tensor

from ccvar_bo.core.cvar import cvar_empirical
from ccvar_bo.problems.base import CVaRProblem


def _per_atom_mu_sigma(
    model: SingleTaskGP,
    x_design: Tensor,
    W_atoms: Tensor,
) -> tuple[Tensor, Tensor]:
    """Analytic per-atom posterior mean and std.

    Args:
        x_design: ``(n_x, d_x)`` candidate designs.
        W_atoms:  ``(M, d_w)`` context atoms.

    Returns:
        mu, sigma -- both ``(n_x, M)`` -- the GP's posterior mean and std at
        the cartesian product (x_i, w_j).
    """
    n_x = x_design.shape[0]
    M = W_atoms.shape[0]
    d_x = x_design.shape[-1]
    d_w = W_atoms.shape[-1]
    x_rep = x_design.unsqueeze(1).expand(n_x, M, d_x)
    w_rep = W_atoms.unsqueeze(0).expand(n_x, M, d_w)
    joint = torch.cat([x_rep, w_rep], dim=-1)
    post = model.posterior(joint)
    mu = post.mean.reshape(n_x, M)
    sigma = post.variance.clamp_min(1e-12).sqrt().reshape(n_x, M)
    return mu, sigma


def _tail_mean(values: Tensor, k: int) -> Tensor:
    """Mean of the top-k entries along the last dimension (right tail)."""
    top_k = torch.topk(values, k=k, dim=-1, largest=True).values
    return top_k.mean(dim=-1)


def lacing_atom(
    model: SingleTaskGP, x_t: Tensor, W_atoms: Tensor, beta: float, k: int,
    mu_sigma_fn=None,
) -> int:
    """Nguyen+2021 lacing-value context selection (shared by CV-UCB and CV-TS).

    Faithful to the original BayesOpt-LV ``run_cvar_UCB_discrete.py`` /
    ``run_cvar_TS_discrete.py`` (zmode="random"): the SAME rule picks ``w`` for
    both CV-UCB and CV-TS. ``k`` is the CVaR tail size ``ceil((1-alpha)*M)``.
    Returns the chosen atom index.

    Steps (matching the original):
      1. Per-atom CI ``[mu - beta*sigma, mu + beta*sigma]``.
      2. Max-uncertainty tail slot: sort upper and lower bounds descending and
         take the rank with the largest gap. (For uniform-weight atoms this is
         exactly the original's risk-level two-pointer merge over VaR thresholds.)
      3. Qualifying atoms = those whose CI CONTAINS the slot:
         ``lower_i <= max_lower + 1e-6 and upper_i >= max_upper - 1e-6`` (the
         original's exact ``if``).
      4. Uniform-RANDOM pick among the qualifying atoms (the original's
         zmode="random": ``uncertain_zs[randint(len)]``).

    The original RAISES if no atom qualifies; a BO loop cannot crash, so the ONLY
    deviation is a fallback (random among the highest-overlap atoms) in that case.
    """
    M = W_atoms.shape[0]
    fn = mu_sigma_fn or _per_atom_mu_sigma
    with torch.no_grad():
        mu_t, sigma_t = fn(model, x_t, W_atoms)
        mu_t = mu_t.view(-1)
        sigma_t = sigma_t.view(-1)
        upper_per_atom = mu_t + beta * sigma_t
        lower_per_atom = mu_t - beta * sigma_t
        upper_sorted, _ = torch.sort(upper_per_atom, descending=True)
        lower_sorted, _ = torch.sort(lower_per_atom, descending=True)
        intervals = upper_sorted[:k] - lower_sorted[:k]
        max_rank = int(intervals.argmax().item())
        max_upper = float(upper_sorted[max_rank].item())
        max_lower = float(lower_sorted[max_rank].item())
        # Strict containment (original's exact qualifying condition).
        contains = (lower_per_atom <= max_lower + 1e-6) & (
            upper_per_atom >= max_upper - 1e-6
        )
        bracket_idx = torch.where(contains)[0]
        if bracket_idx.numel() >= 1:
            pick_idx = int(torch.randint(0, int(bracket_idx.numel()), (1,)).item())
            return int(bracket_idx[pick_idx].item())
        # Original raises ("Query z is None"); fall back to random among the atoms
        # whose CI best overlaps the slot so the loop stays alive + stochastic.
        max_upper_t = torch.full_like(upper_per_atom, max_upper)
        max_lower_t = torch.full_like(lower_per_atom, max_lower)
        overlap = (
            torch.minimum(upper_per_atom, max_upper_t)
            - torch.maximum(lower_per_atom, max_lower_t)
        ).clamp_min(0.0)
        n_fb = max(1, M // 10)
        top_idx = torch.topk(overlap, k=n_fb, largest=True).indices
        pick_idx = int(torch.randint(0, n_fb, (1,)).item())
        return int(top_idx[pick_idx].item())


def propose_rho_ucb(
    model: SingleTaskGP,
    problem: CVaRProblem,
    train_X: Tensor,
    train_Y: Tensor,
    alpha: float,
    beta: float = 3.0,
    num_restarts: int = 5,
    raw_samples: int = 128,
) -> Tensor:
    """Pick the next ``(x, w)`` pair via the Nguyen+2021 CV-UCB rule.

    Args:
        alpha: CVaR confidence level (right-tail; ``alpha=0.9`` means worst 10%).
        beta:  UCB width. Nguyen uses ``beta=3.0`` constant by default.
        num_restarts, raw_samples: passed to ``optimize_acqf``. Bigger budget
            than the 20/512 default because the per-atom CVaR landscape often
            has many shallow local minima.
    """
    del train_X, train_Y
    d_x = problem.d_x
    W_atoms = problem.W_atoms
    M = W_atoms.shape[0]
    k = max(1, math.ceil((1.0 - alpha) * M))

    class _NegLCB_CVaR(torch.nn.Module):
        """``optimize_acqf`` maximizes; we minimize LCB_CVaR, so return its negative."""

        def __init__(self) -> None:
            super().__init__()
            self.X_pending = None

        def set_X_pending(self, X_pending) -> None:  # noqa: D401
            self.X_pending = X_pending

        def forward(self, X: Tensor) -> Tensor:
            # X: (b, q, d_x) with q=1.
            x = X.view(X.shape[0], d_x)
            mu, sigma = _per_atom_mu_sigma(model, x, W_atoms)  # (b, M)
            lower = mu - beta * sigma                          # per-atom LCB
            return -cvar_empirical(lower, alpha)               # (b,) ACTIVE risk

    cand, _ = optimize_acqf(
        acq_function=_NegLCB_CVaR(),
        bounds=problem.bounds_design,
        q=1,
        num_restarts=num_restarts,
        raw_samples=raw_samples,
        options={"batch_limit": 1, "maxiter": 200},
    )
    x_t = cand.view(1, d_x)

    # ----- Nguyen-style lacing-value context selection (shared with CV-TS) -----
    picked = lacing_atom(model, x_t, W_atoms, beta, k)
    return torch.cat([x_t[0], W_atoms[picked]], dim=-1).view(1, problem.d)
