"""Build ONE pushing_lv BO-sourced expert cache (per rotated source goal).

Runs a single rho_ucb campaign on the source goal's own CVaR (n_init=10, 120 iters),
snapshots the fitted GP at the iter-132 (@120) budget under the source's round-robin
kernel {matern_1.5, matern_2.5, rbf}[src%3], and writes a per-source JSON
(pushing_lv_bo_experts/pushing_lv_bo_src{src}.json). The oracle only scores incumbents
during sourcing (irrelevant to the snapshot), so a REDUCED oracle keeps cost down.

One source per invocation -> an 8-task cluster array (sources 0..7).

Usage:  python -m ccvar_bo.experiments.build_pushing_lv_bo_experts <src:0..7>
"""
from __future__ import annotations

import sys

from ccvar_bo.problems.pushing_lv import build_pushing_lv_bo_experts

# bot_alpha for the sweep: recipe_alpha 0.3 -> bot 0.7 (matches exp_pushing_lv_tr_bo).
_ALPHA = 0.7
_K = 8
_ARC = 0.6


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: build_pushing_lv_bo_experts <src:0..7>")
    src = int(sys.argv[1])
    print(f"[build] pushing_lv source {src}: rho_ucb campaign (n_init=10, 120 iters) ...",
          flush=True)
    experts = build_pushing_lv_bo_experts(
        source_idx=src, K=_K, arc=_ARC, alpha=_ALPHA, budgets=(120,), n_init=10,
        seed=11, save=True, skip_existing=True,
        oracle_n_design=64, oracle_n_w=500)
    for t in experts:
        ls = t.ls.view(-1)
        print(f"  {t.name}  kernel={t.kernel}  x-ls={ls[:3].tolist()}  "
              f"w-ls=({ls[-2]:.3f},{ls[-1]:.3f})  noise={t.noise:.2e}", flush=True)


if __name__ == "__main__":
    main()
