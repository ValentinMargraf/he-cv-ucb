"""OURS vs from-scratch single-task NAIVE baselines -> figures_paper/mle/.

The four transfer_select/BMA baselines all get source/pool access; this figure
instead isolates the value of the credal POOL against the GP a practitioner would
actually fit with no transfer at all:
  - rho_ucb_mle   single-task MLE-ARD GP (matern-2.5) + CV-UCB
  - rho_ts_mle    single-task MLE-ARD GP (matern-2.5) + CV-TS
  - random_search sanity floor
vs OURS = transfer_ucb (credal pool + elim), recommended by rule PLOT_RULE
(default 'borda' -- the paper's featured recommender; set PLOT_RULE=pessimistic|medoid
to switch).

Three benchmarks, one panel each (+ mean/median, raw/smooth, shared legend):
  reactor_bo_b120  (BO@120 pool)   oracle 1.523380,  N_INIT 16
  spear_bo300k3_t5 (3-kernel @300) oracle = empirical min over transfer methods, N_INIT 40
  pushing_lv_bo    (rho_ucb pool)  oracle from cache, N_INIT 10
All methods capped to seeds 0-9 for a like-for-like comparison.
"""
from __future__ import annotations

import glob
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _plot_style as S   # noqa: E402  (shared house style)

CAP = 10                          # seeds 0-9 for every method (fair comparison)
OURS = "transfer_ucb"
NAIVE = ["random_search", "rho_ucb_mle", "rho_ts_mle", "rho_kg"]

# Naive baselines are not in the shared palette -> give them distinct CVD-safe
# (Okabe-Ito) colours, kept clearly apart from ours (azure) and random (grey).
NAIVE_C = {"random_search": "#909090", "rho_ucb_mle": "#D55E00", "rho_ts_mle": "#E69F00",
           "rho_kg": "#CC79A7"}
NAIVE_MK = {"random_search": "v", "rho_ucb_mle": "o", "rho_ts_mle": "s", "rho_kg": "^"}
# Named by their ACQUISITION (the surrogate -- single-task MLE, no pool -- is what
# the whole panel contrasts, so it need not be repeated in every label). rho_kg is
# the APPROXIMATE Cakmak KG; mathtext renders in the house family via apply_rc.
NAIVE_L = {"random_search": "Random Search",
           "rho_ucb_mle": "CV-UCB",
           "rho_ts_mle": "CV-TS",
           "rho_kg": r"$\rho\mathregular{KG}^{\mathregular{apx}}$"}

PUSH_ORACLE_CACHE = "ccvar_bo/data/oracle_cache/pushing_lv_t0_alpha0.7.pkl"

BENCH = [
    dict(key="reactor_bo_b120", title="Reactor", n_init=16,
         dir="results/exp_reactor_bo_fair/reactor_runaway_bo_b120", oracle=1.523380),
    dict(key="spear_bo300k3_t5", title="SPEAR (t5)", n_init=40,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo300k3_tr_t5", oracle=None),   # empirical
    dict(key="pushing_lv_bo", title="Robot Push", n_init=10, cap=60,
         dir="results/exp_pushing_lv_tr_bo/pushing_lv_bo", oracle=None),                 # cache; trim to 60-iter horizon

]


def _load(DIR, method, field):
    """field: 'incumbent_true_cvar' or ('incumbent_cvar_by_rule', rule). Seeds capped."""
    d = {}
    for f in glob.glob(f"{DIR}/{method}_seed*.pkl"):
        s = int(os.path.basename(f)[:-4].rsplit("_seed", 1)[1])
        if s >= CAP:
            continue
        r = pickle.load(open(f, "rb"))
        traj = getattr(r, field[0])[field[1]] if isinstance(field, tuple) else getattr(r, field)
        d[s] = [float(v) for v in traj]
    return np.array([d[s] for s in sorted(d)]) if d else np.empty((0, 0))


def _oracle_for(b):
    if b["oracle"] is not None:
        return b["oracle"]
    if b["key"] == "pushing_lv_bo":
        return float(pickle.load(open(PUSH_ORACLE_CACHE, "rb"))["true_cvar_oracle"])
    # spear: empirical best final true CVaR over the well-behaved transfer methods
    best = np.inf
    for m in ("transfer_ucb", "transfer_select_ucb", "transfer_select_ts",
              "transfer_select_kg", "transfer_bma_ucb"):
        Y = _load(b["dir"], m, "incumbent_true_cvar")
        if Y.size:
            best = min(best, float(np.nanmin(Y[:, -1])))
    return best


def panel(b, rule, stat, outdir):
    DIR, n_init, oracle = b["dir"], b["n_init"], _oracle_for(b)
    O = _load(DIR, OURS, ("incumbent_cvar_by_rule", rule))
    if O.size == 0:
        print(f"skip {b['key']}: no ours ({OURS}) results")
        return
    n = min(O.shape[1], n_init + b.get("cap", 10**9))   # trim to a dimension-consistent horizon
    i0, x = S.budget_axis(n, n_init)
    suffix = "" if stat == "mean" else "_median"

    fig, ax = plt.subplots(figsize=S.FIGSIZE)
    S.style_ax(ax)
    S.bo_start_line(ax, n_init)
    counts = [f"ours {O.shape[0]}/{CAP}"]
    for m in NAIVE:                                  # naive baselines: banded, marker-tagged
        Y = _load(DIR, m, "incumbent_true_cvar")
        counts.append(f"{m} {Y.shape[0] if Y.size else 0}/{CAP}")
        if Y.size == 0:
            continue
        Y = Y[:, i0:n] if Y.shape[1] >= n else Y     # guard ragged lengths
        S.band(ax, x[:Y.shape[1]], np.maximum(Y - oracle, S.FLOOR), NAIVE_C[m],
               lw=S.LW_BASE, ls="-", marker=NAIVE_MK[m], alpha=S.A_BASE,
               floor=S.FLOOR, stat=stat)
    S.band(ax, x, np.maximum(O[:, i0:n] - oracle, S.FLOOR), S.C[OURS],       # ours = hero
           lw=S.LW_HERO, alpha=S.A_HERO, floor=S.FLOOR, stat=stat)

    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax.set_xlabel("Budget", color=S.INK_LABEL)
    ax.set_ylabel("CVaR regret", color=S.INK_LABEL)
    S.panel_title(ax, b["title"])
    S.nice_log_yaxis(ax)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    stem = f"{outdir}/{b['key']}_ours_vs_mle{suffix}{S.smooth_tag()}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=190, bbox_inches="tight", facecolor=S.SURFACE)
    plt.close(fig)
    short = [c for c in counts if not c.endswith(f"{CAP}/{CAP}")]
    print(f"wrote {stem}.png / .pdf" + (f"   [UNDER-SEEDED: {', '.join(short)}]" if short else ""))


def legend(outdir):
    """Shared legend: ours + the three naive baselines (house-style panel)."""
    fig, ax = plt.subplots(figsize=(7.5, 0.32))
    ax.axis("off")
    # only baselines that actually have data on disk (so rho_kg appears once run)
    present = [m for m in NAIVE
               if any(glob.glob(f"{b['dir']}/{m}_seed*.pkl") for b in BENCH)]
    handles = [plt.Line2D([], [], color=S.C[OURS], lw=S.LW_HERO, label=S.L[OURS])]
    for m in present:
        handles.append(plt.Line2D([], [], color=NAIVE_C[m], lw=S.LW_BASE,
                                  marker=NAIVE_MK[m], label=NAIVE_L[m]))
    leg = ax.legend(handles=handles, frameon=False, ncol=len(handles), fontsize=8,
                    loc="center", labelcolor=S.INK, handlelength=1.8, columnspacing=1.2,
                    borderaxespad=0)
    for t in leg.get_texts():                 # a bit thicker labels (base weight is light)
        t.set_fontweight("medium")
    fig.savefig(f"{outdir}/mle_legend.pdf", bbox_inches="tight", facecolor=S.SURFACE)
    plt.close(fig)
    print(f"wrote {outdir}/mle_legend.pdf")


if __name__ == "__main__":
    S.apply_rc()
    # One subfolder per recommender rule for OURS; naive baselines are identical
    # across rules (they carry a single plug-in incumbent). PLOT_RULE overrides the set.
    RULES = [os.environ["PLOT_RULE"]] if os.environ.get("PLOT_RULE") else ["borda", "pessimistic", "medoid"]
    for rule in RULES:
        outdir = f"figures_paper/mle/{rule}"
        os.makedirs(outdir, exist_ok=True)
        print(f"########## OURS (rule={rule}) vs naive single-task baselines -> {outdir}/")
        for S.SMOOTH_W in (1, 3):
            for b in BENCH:
                panel(b, rule, "mean", outdir)
                panel(b, rule, "median", outdir)
        S.SMOOTH_W = 1
        legend(outdir)                    # shared legend, identical across rule subfolders
