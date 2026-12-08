"""HE-CV-UCB over a transfer-sourced candidate set.

The candidate set Theta is one frozen GP per source task, taken from
``problem.expert_thetas`` (each an ``ExpertTheta`` whose ARD lengthscales /
outputscale / noise were fit offline on a related source task and are here only
conditioned on the target task's data). Algorithm 1 itself (elimination,
doubly-optimistic acquisition, lacing, recommendation) lives in ``_pool.py``.
"""
from __future__ import annotations

from functools import partial
from typing import Any

from torch import Tensor

from ccvar_bo.core.misspec_gp import fit_fixed_full_gp, fit_map_gp
from ccvar_bo.methods._pool import (
    BETA_DEFAULT,
    PoolEntry,
    TRACKED_RULES,
    XI_DEFAULT,
    _propose_with_pool,
    _recommend_with_pool,
    _recommend_with_pool_all_rules,
)


def _transfer_pool(problem) -> list[PoolEntry]:
    """Build the credal pool: one frozen-hyperparameter GP per source expert,
    plus (when ``problem.add_hedge_members``) the MLE-refit-on-target member and
    a paranoid short-ell_w member -- making the pool a strict hedge over the
    transfer_select / rho_ucb baselines (the 'credal set CONTAINS MLL' framing)."""
    experts = getattr(problem, "expert_thetas", None)
    if not experts:
        raise ValueError(
            "transfer_ucb requires a non-empty problem.expert_thetas "
            f"(one ExpertTheta per source task); {type(problem).__name__} exposes "
            f"{experts!r}."
        )
    pool: list[PoolEntry] = [
        (
            th.name,
            partial(
                fit_fixed_full_gp,
                ell=th.ls,
                outputscale=th.outputscale,
                noise=th.noise,
                kernel=th.kernel,
            ),
        )
        for th in experts
    ]
    if getattr(problem, "add_hedge_members", False):
        import numpy as np
        noise_med = float(np.median([th.noise for th in experts]))
        short_ell = [0.5] * problem.d_x + [0.05] * problem.d_w
        # mle_refit duplicates the standalone rho_ucb baseline; problems can opt
        # out via add_mle_refit_member=False to keep our pool IDENTICAL to the
        # transfer_select / transfer_bma source-expert pool.
        if getattr(problem, "add_mle_refit_member", True):
            pool.append(("mle_refit", partial(fit_map_gp, kernel="matern_2.5")))
        # The hand-inserted, uncalibrated short-ell_w "paranoid" member poisons
        # the Gamma-maximin (pessimistic) recommender; problems can opt out via
        # add_paranoid_member=False to run the de-artificialized natural pool.
        if getattr(problem, "add_paranoid_member", True):
            pool.append((
                "paranoid",
                partial(fit_fixed_full_gp, ell=short_ell, outputscale=1.0,
                        noise=noise_med, kernel="matern_2.5"),
            ))
    return pool



def propose_transfer_ucb(
    model,                          # noqa: ARG001 -- loop passes a fitted GP; unused
    problem,
    train_X: Tensor,
    train_Y: Tensor,
    alpha: float,
    *,
    state: dict[str, Any] | None = None,
    beta: float = BETA_DEFAULT,
    xi: float = XI_DEFAULT,
) -> tuple[Tensor, dict[str, Any]]:
    """Algorithm-1 proposer over the transfer-sourced credal pool."""
    pool = _transfer_pool(problem)
    return _propose_with_pool(pool, problem, train_X, train_Y, alpha, state, beta, xi)



def recommend_transfer_ucb(
    model,                          # noqa: ARG001
    problem,
    alpha: float,
    train_X: Tensor,
    train_Y: Tensor,
    *,
    state: dict[str, Any] | None = None,
) -> Tensor:
    """Medoid recommender on the transfer pool. Medoid = cross-member
    centrality; the {mean, median, pessimistic, pessimistic_band, borda} rules are
    scored alongside every iteration via :func:`recommend_tracked_rules_transfer_ucb`
    so the recommender choice is a post-hoc read-off, not an assertion."""
    pool = _transfer_pool(problem)
    return _recommend_with_pool(
        pool, problem, alpha, train_X, train_Y, state, rule="medoid"
    )



def recommend_tracked_rules_transfer_ucb(
    model,                          # noqa: ARG001
    problem,
    alpha: float,
    train_X: Tensor,
    train_Y: Tensor,
    *,
    state: dict[str, Any] | None = None,
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Track every default rule's (x_hat, source-member) on the transfer pool so the
    BO loop logs each rule's regret trajectory under ``regret_by_rule`` -- enabling
    post-hoc recommender re-scoring (medoid vs pessimistic vs borda ...) with no
    re-running."""
    allx, allsrc = _recommend_with_pool_all_rules(
        _transfer_pool(problem), problem, alpha, train_X, train_Y, state)
    return ({k: allx[k] for k in TRACKED_RULES},
            {k: allsrc[k] for k in TRACKED_RULES})
