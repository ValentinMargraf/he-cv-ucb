"""Benchmark problems used in the paper.

  - spike_testbed            : synthetic spike objective (Figure 1, RQ2)
  - pushing_lv_bo            : robot pushing, transfer across rotated goals (RQ3/RQ4)
  - reactor_runaway_bo*      : semi-batch reactor thermal runaway, transfer across scales (RQ3/RQ4)
  - spear_cluster_*_tr_t{c}  : SPEAR SAT-solver configuration, transfer across instance clusters (RQ3/RQ4)
"""
from __future__ import annotations

from ccvar_bo.problems.base import CVaRProblem
from ccvar_bo.problems.pushing_lv import PushingLVCVaR
from ccvar_bo.problems.reactor_runaway import ReactorRunawayCVaR
from ccvar_bo.problems.spear_cluster_transfer import SpearClusterTransferCVaR
from ccvar_bo.problems.spike_testbed import SpikeTestbedBerkInitCVaR, SpikeTestbedCVaR


def _named(problem: CVaRProblem, name: str) -> CVaRProblem:
    """Give a registry variant its own ``name`` (``run.py`` keys the results dir on it)."""
    problem.name = name
    return problem


_REGISTRY = {
    "spike_testbed": SpikeTestbedCVaR,
    "spike_testbed_binit": SpikeTestbedBerkInitCVaR,
    # Robot pushing: pool = one GP per rotated source goal, BO-sourced at budget 120.
    "pushing_lv_bo": lambda **kw: _named(
        PushingLVCVaR(expert_source="bo", bo_expert_budgets=(120,), **kw), "pushing_lv_bo"),
    # Reactor: pool from BO runs on source scales; b60/b120 = single snapshot budget,
    # bo = all snapshots (27 members), k* = random sub-pools for the pool-size study.
    "reactor_runaway_bo": lambda **kw: _named(
        ReactorRunawayCVaR(expert_source="bo", **kw), "reactor_runaway_bo"),
    "reactor_runaway_bo_b60": lambda **kw: _named(
        ReactorRunawayCVaR(expert_source="bo", bo_expert_budgets=(60,), **kw),
        "reactor_runaway_bo_b60"),
    "reactor_runaway_bo_b120": lambda **kw: _named(
        ReactorRunawayCVaR(expert_source="bo", bo_expert_budgets=(120,), **kw),
        "reactor_runaway_bo_b120"),
    **{f"reactor_runaway_bo_k{k}": (lambda k: lambda **kw: _named(
        ReactorRunawayCVaR(expert_source="bo", pool_subsample_k=k, **kw),
        f"reactor_runaway_bo_k{k}"))(k) for k in (3, 9, 18)},
    "reactor_runaway_bo_k27": lambda **kw: _named(
        ReactorRunawayCVaR(expert_source="bo", **kw), "reactor_runaway_bo_k27"),
    # SPEAR: target cluster c, pool = GPs (three kernels, k3) fit on the other clusters'
    # BO runs at budget b; spear_cluster_tr_t{c} = offline uniform-sample pool.
    **{f"spear_cluster_tr_t{c}": (lambda c: lambda **kw: _named(
        SpearClusterTransferCVaR(target=c, **kw), f"spear_cluster_tr_t{c}"))(c)
        for c in range(8)},
    **{f"spear_cluster_bo{b}k3_tr_t{c}": (lambda b, c: lambda **kw: _named(
        SpearClusterTransferCVaR(target=c, expert_source="bo", bo_budget=b, kernels3=True, **kw),
        f"spear_cluster_bo{b}k3_tr_t{c}"))(b, c)
        for b in (120, 300) for c in range(8)},
}


def get_problem(name: str) -> CVaRProblem:
    """Instantiate a registered problem by name."""
    key = name.lower()
    if key not in _REGISTRY:
        raise KeyError(f"Unknown problem {name!r}; available: {sorted(_REGISTRY)}")
    return _REGISTRY[key]()


__all__ = ["CVaRProblem", "get_problem"]
