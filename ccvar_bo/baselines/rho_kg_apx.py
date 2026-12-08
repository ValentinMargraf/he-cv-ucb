"""rho_kg_apx: a lighter-MC variant of rho_kg.

Same qLogNEI+CVaR machinery as ``rho_kg`` but with a smaller MC budget so
the per-iteration cost is much lower. Used in the paper-suite benchmark as
a faster alternative to the full-cost ρKG approximation.
"""
from __future__ import annotations

from torch import Tensor

from ccvar_bo.baselines.rho_kg import propose_rho_kg
from ccvar_bo.problems.base import CVaRProblem


def propose_rho_kg_apx(
    model,
    problem: CVaRProblem,
    train_X: Tensor,
    train_Y: Tensor,
    alpha: float,
) -> Tensor:
    """Cheaper version of propose_rho_kg with reduced MC budget AND a bounded memory
    footprint. This is what the ``rho_kg`` name dispatches to, so the naive KG baseline
    and transfer_select_kg share one acquisition and differ only in the model.

    Memory (measured 2026-07-25 on reactor, M=256 atoms, n=56): the driver is that
    InputPerturbation expands every point into all M atoms, so qLogNEI's baseline
    covariance holds (n_baseline*M)^2 float64 entries -- 1.53 GB, peaking past 24 GB.
    ``init_batch_limit`` chunks optimize_acqf's raw-init (pure evaluation order, does
    not move the selected point) but is NOT sufficient on its own, and ``prune_baseline``
    cannot rescue it either: BoTorch materializes the full expanded posterior BEFORE
    pruning, i.e. it OOMs on the way in. What bounds it is rho_kg's DEFAULT_MAX_BASELINE
    cap, applied before the acqf is built. ``mc_samples`` 64->32 lowers cost further.

    Caveat for the paper: the baseline cap and the halved MC budget DO shift which point
    is selected -- all M atoms stay exact (CVaR objective + worst-atom lacing), but the
    NEI incumbent reference is approximated by the k best-so-far points."""
    return propose_rho_kg(
        model=model,
        problem=problem,
        train_X=train_X,
        train_Y=train_Y,
        alpha=alpha,
        num_restarts=5,
        raw_samples=128,
        mc_samples=32,
        prune_baseline=True,
        batch_limit=4,
        init_batch_limit=16,
    )
