"""Reactor BO-SOURCED pool @120, FAIR band (raw beta=3, xi=0.5). Two figures,
using the shared house style in ccvar_bo/_plot_style.py (same colours / labels /
spines / bands as the spear + spike paper figures).

  FIG 1  figures_paper/reactor_bo_b120_vs_baselines.png/.pdf
    Two ours-variants (tail elim = hero, legacy elim = prior-art rule), both with
    the BORDA recommender, vs the baselines (select-UCB, select-TS, BMA-UCB).
    Budget vs regret, mean +- 1 s.e. (or median + IQR), log-y.

  FIG 2  _reactor_bo_b120_pool_size.png
    Surviving pool size over BO iterations for the four elimination strategies.
"""
from __future__ import annotations

import collections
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

DIR = "results/exp_reactor_bo_fair/reactor_runaway_bo_b120"
ORACLE = 1.523380
N_INIT = 16
POOL0 = 9

# 20-seed mode (env PLOT_20SEEDS=1): only include methods with all 20 seeds
# (0-19), cap to those seeds, and write into figures_paper/20seeds/. Default off
# -> unchanged behaviour (loads whatever seeds exist, writes to figures_paper/).
_S20 = bool(os.environ.get("PLOT_20SEEDS"))
_FIGROOT = "figures_paper/20seeds" if _S20 else "figures_paper"
_REQ = 20 if _S20 else 1

BASE_METHODS = ["transfer_select_ucb", "transfer_select_ts", "transfer_select_kg",
                "transfer_bma_ucb"]
POOL_METHODS = ["transfer_ucb_noelim", "transfer_ucb", "transfer_ucb_ru_elim", "transfer_ucb_union"]


def _present(methods):
    """Keep only methods that actually have result pkls on disk, so a baseline
    that has not been run yet (e.g. KG before its cluster sweep lands) is silently
    skipped instead of crashing the plot."""
    return [m for m in methods
            if len([f for f in glob.glob(f"{DIR}/{m}_seed*.pkl")
                    if int(os.path.basename(f)[:-4].rsplit("_seed", 1)[1]) < 20]) >= _REQ]


def _load_traj(method, field):
    """field: 'incumbent_true_cvar' or ('incumbent_cvar_by_rule', rule)."""
    d = {}
    for f in glob.glob(f"{DIR}/{method}_seed*.pkl"):
        s = int(os.path.basename(f)[:-4].rsplit("_seed", 1)[1])
        if _S20 and s >= 20:
            continue
        r = pickle.load(open(f, "rb"))
        traj = getattr(r, field[0])[field[1]] if isinstance(field, tuple) else getattr(r, field)
        d[s] = [float(v) for v in traj]
    return np.array([d[s] for s in sorted(d)])


def fig_regret(rule, outdir, stat="mean"):
    base_methods = _present(BASE_METHODS)
    base = {m: _load_traj(m, "incumbent_true_cvar") for m in base_methods}
    ours = _present(S.OURS_HEADLINE)
    traj = {m: _load_traj(m, ("incumbent_cvar_by_rule", rule)) for m in ours}
    O = traj["transfer_ucb"]
    n = O.shape[1]
    i0, x = S.budget_axis(n, N_INIT)         # keep the last SHOW_INIT init evals visible
    suffix = "" if stat == "mean" else "_median"

    fig, ax = plt.subplots(figsize=S.FIGSIZE)
    S.style_ax(ax)
    S.bo_start_line(ax, N_INIT)
    # baselines: recessive solid grey lines (marker-tagged) with a faint band
    for m in base_methods:
        S.band(ax, x, np.maximum(base[m][:, i0:n] - ORACLE, S.FLOOR), S.C[m],
               lw=S.LW_BASE, ls=S.DASH[m], marker=S.MARKER.get(m),
               alpha=S.A_BASE, floor=S.FLOOR, stat=stat)
    # ours: azure HE-CV-UCB first, then the green RU variant on top; each banded
    for m in [k for k in S.OURS_HEADLINE if k in traj]:
        S.band(ax, x, np.maximum(traj[m][:, i0:n] - ORACLE, S.FLOOR), S.C[m],
               lw=S.LW_HERO, alpha=(S.A_HERO if m == "transfer_ucb" else 0.10),
               floor=S.FLOOR, stat=stat)

    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax.set_xlabel("Budget", color=S.INK_LABEL)
    ax.set_ylabel("CVaR regret", color=S.INK_LABEL)
    S.panel_title(ax, "Reactor")
    S.nice_log_yaxis(ax)
    fig.tight_layout()                       # legend-less panel; shared legend saved separately
    os.makedirs(outdir, exist_ok=True)
    stem = f"{outdir}/reactor_bo_b120_vs_baselines{suffix}{S.smooth_tag()}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=190, bbox_inches="tight", facecolor=S.SURFACE)
    plt.close(fig)
    print(f"wrote {stem}.png / .pdf")


def fig_pool():
    fig, ax = plt.subplots(figsize=S.FIGSIZE)
    S.style_ax(ax)
    n_iter = 40
    x = np.arange(1, n_iter + 1) + N_INIT
    for m in POOL_METHODS:
        surv = []
        for f in sorted(glob.glob(f"{DIR}/{m}_seed*.pkl")):
            r = pickle.load(open(f, "rb"))
            killed_at = collections.Counter(e["iter"] for e in r.elim_history)
            cnt, row = POOL0, []
            for it in range(1, n_iter + 1):
                cnt -= killed_at.get(it, 0)
                row.append(cnt)
            surv.append(row)
        Y = np.array(surv)
        lw = S.LW_HERO if m == "transfer_ucb_tail" else 2.2
        S.band(ax, x, Y, S.C[m], lw=lw, label=S.L[m], smooth=1)   # pool size: raw counts
        ax.annotate(f"{Y.mean(0)[-1]:.1f}", xy=(x[-1], Y.mean(0)[-1]), xytext=(6, 0),
                    textcoords="offset points", color=S.C[m], fontsize=9, va="center")
    ax.axhline(POOL0, color=S.SPINE, lw=1, ls=":", zorder=0)
    ax.set_ylim(0, POOL0 + 0.6)
    ax.set_xlabel("evaluations spent  (16 init + BO iterations)", color=S.INK_LABEL)
    ax.set_ylabel("surviving credal-pool size  (of 9 experts)", color=S.INK_LABEL)
    ax.set_title("BO-sourced pool (@120): how aggressively each rule prunes",
                 fontsize=11.5, color=S.INK, loc="left", pad=8)
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=S.INK)
    fig.tight_layout()
    _pool_png = f"{_FIGROOT}/_reactor_bo_b120_pool_size.png"
    fig.savefig(_pool_png, dpi=170, bbox_inches="tight", facecolor=S.SURFACE)
    plt.close(fig)
    print(f"wrote {_pool_png}")


if __name__ == "__main__":
    S.apply_rc()
    for rule in ("medoid", "borda", "pessimistic"):   # main paper uses pessimistic; appendix shows all
        outdir = f"{_FIGROOT}/{rule}"
        for S.SMOOTH_W in (1, 3):        # raw + moving-average(3) variants side by side
            fig_regret(rule, outdir, "mean")
            fig_regret(rule, outdir, "median")
        S.SMOOTH_W = 1
        os.makedirs(outdir, exist_ok=True)
        S.legend_panel(S.OURS_HEADLINE, _present(BASE_METHODS), f"{outdir}/reactor_legend")
    try:
        fig_pool()   # optional diagnostic; the paper's pool figure is elim_pool_multiples
    except Exception as e:
        print(f"[warn] reactor fig_pool skipped: {e}")
