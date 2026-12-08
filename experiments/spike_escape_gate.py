"""Semi-synthetic spike-testbed ESCAPE gate (cluster-ready, self-contained).

The 2-D analytic spike testbed (``spike_testbed`` figure function, d_x=d_w=1) with
a RESTRICTED Berkenkamp init (init env w < 0.70, so the tail spike at w~0.85 is
never seen up front) and a HAND-SET transfer-expert pool:

    * 1 ORACLE  -- ell_w = rho = 0.04 (resolves the spike); realizable p*.
    * K OVERSMOOTHERS -- ell_w geometrically spaced in [0.8, 10] (smooth the spike
      away). All Matern-2.5, outputscale 1, small noise.

Question: elimination/credal methods (``transfer_ucb`` / ``_combined``) ESCAPE the
mean-optimal trap (x~0.15, CVaR-worst) to the safe design (x~0.72, CVaR-optimal),
while hard selection (``transfer_select_{ucb,ts,kg}``) commits to an oversmoother
and stays trapped, and soft averaging (``transfer_bma``) is DILUTED into the trap
as K grows.

Cheap (analytic truth). Runs the chosen ``--methods`` x seeds for each ``--K`` and
MERGES into results/<out>/spike_escape_K<K>.pkl (+ summary_K<K>.csv) -- so you can
fill in extra methods later without clobbering earlier results.

Usage:
    # full set:
    python experiments/spike_escape_gate.py --K 8 --seeds 20 --out results/spike_escape
    # only the two extra select baselines (merged alongside existing results):
    python experiments/spike_escape_gate.py --K 8 --seeds 20 \
        --methods transfer_select_ts,transfer_select_kg --out results/spike_escape
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import traceback

import numpy as np
import torch

from ccvar_bo.core.loop import run_bo
from ccvar_bo.problems._transfer import ExpertTheta
from ccvar_bo.problems.spike_testbed import SpikeTestbedBerkInitCVaR

torch.set_default_dtype(torch.double)

ALL_METHODS = ["transfer_select_ucb", "transfer_select_ts", "transfer_select_kg",
               "transfer_bma_ucb", "transfer_ucb"]
CVAR_OPT = -0.550    # safe design x~0.72 (true CVaR_0.9)
CVAR_TRAP = 0.928    # mean-optimal trap x~0.15
ELL_X = 0.10         # fixed design lengthscale (matched to the x-feature scale)
ELL_ORACLE_W = 0.04  # = spike width rho -> resolves the spike
NOISE = 0.01
ESCAPE_THRESH = 0.2  # final CVaR below this => escaped the trap
CSV_FIELDS = ["K", "method", "seed", "final_cvar", "regret", "escaped", "n_surv", "pool_size"]


def build_pool(K: int, under_ell_w: float | None = None) -> list[ExpertTheta]:
    """1 oracle (short ell_w) + K oversmoothers (long ell_w in [0.8, 10]).

    If ``under_ell_w`` is given, ALSO inject one UNDERSMOOTHER member with that
    ell_w (< ELL_ORACLE_W). This is the robustness probe: an ell_w below the true
    spike width rho=0.04 is doubly-optimistic, tends to monopolise the acquisition
    and evade elimination -- so it tests whether the escape survives dropping the
    ``min(ell_w) = rho`` lower-bound assumption baked into the hand-set pool.
    """
    def th(name: str, ell_w: float) -> ExpertTheta:
        return ExpertTheta(name, torch.tensor([ELL_X, ell_w]), 1.0, NOISE, kernel="matern_2.5")
    pool = [th("oracle", ELL_ORACLE_W)]
    if K > 0:
        for i, e in enumerate(np.geomspace(0.8, 10.0, K)):
            pool.append(th(f"over{i}", float(e)))
    if under_ell_w is not None:
        pool.append(th("under", float(under_ell_w)))
    return pool


def _tolist(v):
    try:
        return [float(z) for z in v]
    except Exception:
        return None


def _summary_row(K: int, m: str, seed: int, rec: dict, pool_size: int) -> dict:
    final = rec["inc_cvar"][-1]
    return {"K": K, "method": m, "seed": seed, "final_cvar": round(final, 4),
            "regret": round(final - CVAR_OPT, 4), "escaped": int(final < ESCAPE_THRESH),
            "n_surv": len(rec["surv"]), "pool_size": pool_size}


def run_K(K: int, methods: list[str], seeds: list[int], n_init: int, n_iters: int,
          alpha: float, m_atoms: int, out_dir: str, under_ell_w: float | None = None) -> None:
    """Run the requested methods x seeds for one K; MERGE into the per-K pickle;
    rebuild the per-K CSV from the full (merged) store."""
    tag = f"K{K}" + (f"_under{under_ell_w:g}" if under_ell_w is not None else "")
    pool_size = K + 1 + (1 if under_ell_w is not None else 0)
    pkl = os.path.join(out_dir, f"spike_escape_{tag}.pkl")
    meta = {"K": K, "n_init": n_init, "n_iters": n_iters, "alpha": alpha,
            "cvar_opt": CVAR_OPT, "cvar_trap": CVAR_TRAP}
    if os.path.exists(pkl):                       # MERGE: preserve prior methods' runs
        with open(pkl, "rb") as f:
            store = pickle.load(f)
        store.setdefault("meta", meta)
        store.setdefault("runs", {})
    else:
        store = {"meta": meta, "runs": {}}

    for m in methods:
        n_esc = 0
        for seed in seeds:
            try:
                p = SpikeTestbedBerkInitCVaR(m_atoms=m_atoms)
                p.expert_thetas = build_pool(K, under_ell_w=under_ell_w)
                res = run_bo(p, m, seed=seed, alpha=alpha, n_init=n_init, n_iters=n_iters)
                rec = {"inc_cvar": _tolist(res.incumbent_true_cvar),
                       "by_rule": {k: _tolist(v) for k, v in getattr(res, "incumbent_cvar_by_rule", {}).items()},
                       "surv": [str(s) for s in getattr(res, "theta_surv", [])]}
                store["runs"][(m, seed)] = rec
                n_esc += int(rec["inc_cvar"][-1] < ESCAPE_THRESH)
            except Exception as e:  # noqa: BLE001 -- one bad run must not abort the sweep
                print(f"[warn] K={K} {m} seed{seed} FAILED: {e}\n{traceback.format_exc()}", flush=True)
            with open(pkl, "wb") as f:            # incremental, kill-resilient
                pickle.dump(store, f)
        print(f"K={K:>2} {m:<24} {n_esc}/{len(seeds)} escaped", flush=True)

    # rebuild the per-K CSV from the FULL merged store (all methods present)
    with open(os.path.join(out_dir, f"summary_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for (m, seed), rec in sorted(store["runs"].items()):
            if rec and rec.get("inc_cvar"):
                w.writerow(_summary_row(K, m, seed, rec, pool_size))


def main() -> None:
    ap = argparse.ArgumentParser(description="Spike-testbed escape gate (ours vs select/BMA).")
    ap.add_argument("--K", type=str, default="8",
                    help="oversmoother count(s): single int or comma list.")
    ap.add_argument("--seeds", type=int, default=20, help="number of seeds (0..seeds-1).")
    ap.add_argument("--methods", type=str, default=",".join(ALL_METHODS),
                    help="comma list of methods to run (merged into existing results).")
    ap.add_argument("--n-init", type=int, default=8)
    ap.add_argument("--n-iters", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.9, help="CVaR level (0.9 = worst 10%%).")
    ap.add_argument("--m-atoms", type=int, default=64)
    ap.add_argument("--under-ell-w", type=float, default=None,
                    help="inject an UNDERSMOOTHER member with this ell_w (<0.04) to "
                         "probe robustness; writes to *_under<val> tagged files.")
    ap.add_argument("--out", type=str, default="results/spike_escape")
    args = ap.parse_args()

    Ks = [int(k) for k in str(args.K).split(",") if k.strip() != ""]
    methods = [m.strip() for m in args.methods.split(",") if m.strip() != ""]
    unknown = [m for m in methods if m not in ALL_METHODS]
    if unknown:
        raise SystemExit(f"unknown method(s) {unknown}; valid: {ALL_METHODS}")
    seeds = list(range(args.seeds))
    os.makedirs(args.out, exist_ok=True)
    print(f"methods={methods}  K={Ks}  seeds={len(seeds)}", flush=True)
    for K in Ks:
        run_K(K, methods, seeds, args.n_init, args.n_iters, args.alpha, args.m_atoms, args.out)
    print(f"DONE. Merged per-K trajectory pickles + summary_K*.csv under {args.out}/", flush=True)


if __name__ == "__main__":
    main()
