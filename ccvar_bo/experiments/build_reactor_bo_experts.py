"""Pre-build the BO-sourced reactor transfer-expert pool (one-time, cached).

Each source reactor scale gets ONE real CVaR-BO run (rho_ucb), snapshotted at
budgets 30 / 60 / 120: the 30-iter snapshot is a data-poor tail-blind OVERSMOOTHER
(bench reactors never ignite -> the run concentrates on the aggressive optimum),
the 120-iter one is mature (matches microgrid; 80 under-fit -> noisy ell_w). So the
credal pool spans fit-maturity -- both the oversmoother (to prune) and the resolver.
3-kernel round-robin across sources.

Writes ccvar_bo/data/reactor_bo_experts/target{t}_alpha{a}_snap30-60-120.pkl
(9 sources x 3 snapshots = 27 experts), which the reactor_runaway_bo registry
entry loads. Idempotent: re-running skips a cache already present.

Usage (cluster-cheap; ~1-2 h locally):
    cd ccvar_bo && python -m ccvar_bo.experiments.build_reactor_bo_experts
"""
from __future__ import annotations

import time

from ccvar_bo.problems.reactor_runaway import (
    TARGET_SCALE, build_bo_expert_pool, recipe_to_bot, _REACTOR_RECIPE_ALPHA)


def main() -> None:
    t0 = time.time()
    experts = build_bo_expert_pool(TARGET_SCALE, save=True, skip_existing=True)
    dt = time.time() - t0
    experts_list = experts if isinstance(experts, (list, tuple)) else []
    by_budget: dict[str, list[float]] = {}
    for th in experts_list:
        b = th.name.split("@")[1]
        by_budget.setdefault(b, []).append(float(th.ls[-1]))   # last env lengthscale
    summary = {b: [round(min(v), 2), round(max(v), 2)] for b, v in sorted(by_budget.items())}
    print(f"[bo-experts] reactor target={TARGET_SCALE} alpha={recipe_to_bot(_REACTOR_RECIPE_ALPHA):g}: "
          f"{len(experts_list)} experts in {dt:.0f}s; ell_w[dim5] min/max by budget = {summary}",
          flush=True)


if __name__ == "__main__":
    main()
