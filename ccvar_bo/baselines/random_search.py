"""Random search baseline: Sobol over the design, evaluate at every W-atom.

Each "BO iteration" picks one design x via Sobol and emits *one* (x, w)
evaluation -- the next w-atom in a deterministic cyclic order -- so the
budget is identical to the other methods. The accompanying joint GP is
fitted to all observations so the recommendation step shares the same
surrogate as the EI/rho-KG baselines.
"""
from __future__ import annotations

import torch
from botorch.models.gp_regression import SingleTaskGP
from torch import Tensor
from torch.quasirandom import SobolEngine

from ccvar_bo.problems.base import CVaRProblem


class _RandomState:
    """Per-method state for the Sobol engine + atom cursor."""

    def __init__(self, problem: CVaRProblem, seed: int) -> None:
        self.engine = SobolEngine(
            dimension=problem.d_x, scramble=True, seed=seed
        )
        self.atom_cursor = 0


# Maintain a module-level cache keyed by id(problem), seed. The BO loop calls
# ``reset_random_state(problem, seed)`` before the first proposal.
_STATE: dict[tuple[int, int], _RandomState] = {}


def reset_random_state(problem: CVaRProblem, seed: int) -> None:
    """Re-initialize the per-run Sobol engine and atom cursor."""
    _STATE[(id(problem), seed)] = _RandomState(problem, seed)


def propose_random(
    model: SingleTaskGP,  # unused; kept for proposer signature parity
    problem: CVaRProblem,
    train_X: Tensor,
    train_Y: Tensor,
    alpha: float,  # unused
    seed: int = 0,
) -> Tensor:
    """Return a single (x, w) pair drawn from Sobol(X_design) x cyclic(W_atoms)."""
    del model, train_X, train_Y, alpha
    key = (id(problem), seed)
    if key not in _STATE:
        reset_random_state(problem, seed)
    state = _STATE[key]
    u = state.engine.draw(1, dtype=problem.dtype).to(problem.device)
    lo, hi = problem.bounds_design[0], problem.bounds_design[1]
    x = lo + u * (hi - lo)
    M = problem.W_atoms.shape[0]
    w = problem.W_atoms[state.atom_cursor % M : state.atom_cursor % M + 1]
    state.atom_cursor += 1
    return torch.cat([x, w], dim=-1).view(1, problem.d)
