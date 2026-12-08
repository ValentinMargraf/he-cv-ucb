"""Generate persisted K=8 spike-escape runs of HE-CV-UCB so the
elimination ablation can plot surviving-pool-size over BO iterations, matching
the paper's spike panels (SpikeTestbedBerkInitCVaR, build_pool(8) = 9 experts).

The paper's spike_escape_gate stores only FINAL survivors, so per-iteration elim
timing is lost. Here we save the FULL run objects (carry elim_history +
incumbent_src_by_rule) per seed -- same schema the ablation reader expects for
every other target. Same problem/pool/budget as the K=8 headline figures.

  results/exp_spike_elim/spike_k8/{method}_seed{S}.pkl
"""
import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ccvar_bo.core.loop import run_bo
from experiments.spike_escape_gate import build_pool, SpikeTestbedBerkInitCVaR

METHODS = ["transfer_ucb"]
OUT = "results/exp_spike_elim/spike_k8"


def main(seeds, K, n_init, n_iters, alpha, m_atoms):
    os.makedirs(OUT, exist_ok=True)
    pool0 = K + 1                              # 1 oracle + K oversmoothers
    print(f"spike K={K} (pool {pool0} experts)  n_init={n_init} n_iters={n_iters} "
          f"alpha={alpha} m_atoms={m_atoms}  seeds={list(seeds)}", flush=True)
    for meth in METHODS:
        for s in seeds:
            p = SpikeTestbedBerkInitCVaR(m_atoms=m_atoms)
            p.expert_thetas = build_pool(K)
            r = run_bo(p, meth, seed=s, alpha=alpha, n_init=n_init, n_iters=n_iters)
            with open(f"{OUT}/{meth}_seed{s}.pkl", "wb") as fh:
                pickle.dump(r, fh)
            print(f"  {meth} seed{s}: {len(getattr(r,'elim_history',[]))} elim events "
                  f"({len(getattr(r,'theta_surv',[]))}/{pool0} survive)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--n_init", type=int, default=8)
    ap.add_argument("--n_iters", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--m_atoms", type=int, default=64)
    a = ap.parse_args()
    main(range(a.seeds), a.K, a.n_init, a.n_iters, a.alpha, a.m_atoms)
