"""Robot-push (pushing_lv) GOAL-transfer, BO-SOURCED pool (8 experts), FAIR band
(raw beta=3, xi=0.5). Paper figures in the shared house style (_plot_style.py),
matching the reactor / spear / spike panels exactly.

Single ours line (HE-CV-UCB = azure hero, the borda recommender over the surviving
pool) vs the baselines (CV-UCB, CV-TS, CV-KG, BMA-UCB, random search). No
elimination variants were run for this row, so there is one ours curve and no
pool-size panel.

Regret = incumbent_true_cvar - true_cvar_oracle (minimisation). The oracle is read
from ccvar_bo/data/oracle_cache/pushing_lv_t0_alpha0.7.pkl. Runs still in flight
are safe: methods/seeds are loaded from whatever pkls exist on disk.

Writes one regret panel per recommender rule into figures_paper/{rule}/, mean +-1
s.e. and median + IQR, raw + moving-average(3), pdf + png; plus a shared legend.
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

DIR = "results/exp_pushing_lv_tr_bo/pushing_lv_bo"
ORACLE_CACHE = "ccvar_bo/data/oracle_cache/pushing_lv_t0_alpha0.7.pkl"
N_INIT = 10                                     # 2*d (d=5)
MAX_ITERS = 60                                  # dimension-consistent horizon (spike 30 < reactor 40 < robot 60 < SPEAR 80); trims the 100-iter data
RULES = ("medoid", "borda", "pessimistic")

BASE_METHODS = ["transfer_select_ucb", "transfer_select_ts", "transfer_select_kg",
                "transfer_bma_ucb", "random_search"]

# 20-seed mode (env PLOT_20SEEDS=1): only methods with all 20 seeds (0-19),
# cap to those seeds, write into figures_paper/20seeds/{rule}/. Default off.
_S20 = bool(os.environ.get("PLOT_20SEEDS"))
_CAP = int(os.environ.get("PLOT_SEED_CAP") or 0) or None   # e.g. 10 -> use only seeds 0-9
_FIGROOT = "figures_paper/20seeds" if _S20 else "figures_paper"
_REQ = 20 if _S20 else 1


def _oracle():
    return float(pickle.load(open(ORACLE_CACHE, "rb"))["true_cvar_oracle"])


def _present(methods):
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
        if _CAP and s >= _CAP:
            continue
        r = pickle.load(open(f, "rb"))
        traj = getattr(r, field[0])[field[1]] if isinstance(field, tuple) else getattr(r, field)
        d[s] = [float(v) for v in traj]
    n = min(len(v) for v in d.values())
    return np.array([d[s][:n] for s in sorted(d)])


def fig_regret(rule, outdir, stat="mean"):
    ORACLE = _oracle()
    base_methods = _present(BASE_METHODS)
    base = {m: _load_traj(m, "incumbent_true_cvar") for m in base_methods}
    ours = _present(S.OURS_HEADLINE)
    traj = {m: _load_traj(m, ("incumbent_cvar_by_rule", rule)) for m in ours}
    O = traj["transfer_ucb"]
    n = min([O.shape[1]] + [base[b].shape[1] for b in base])
    n = min(n, N_INIT + MAX_ITERS)               # trim to a dimension-consistent horizon
    i0, x = S.budget_axis(n, N_INIT)             # keep the last SHOW_INIT init evals visible
    suffix = "" if stat == "mean" else "_median"

    fig, ax = plt.subplots(figsize=S.FIGSIZE)
    S.style_ax(ax)
    S.bo_start_line(ax, N_INIT)
    # baselines: recessive solid grey lines (marker-tagged) with a faint band
    for m in base_methods:
        S.band(ax, x, np.maximum(base[m][:, i0:n] - ORACLE, S.FLOOR), S.C[m],
               lw=S.LW_BASE, ls=S.DASH[m], marker=S.MARKER.get(m),
               alpha=S.A_BASE, floor=S.FLOOR, stat=stat)
    # ours: azure HE-CV-UCB hero line, banded
    for m in [k for k in S.OURS_HEADLINE if k in traj]:
        S.band(ax, x, np.maximum(traj[m][:, i0:n] - ORACLE, S.FLOOR), S.C[m],
               lw=S.LW_HERO, alpha=S.A_HERO, floor=S.FLOOR, stat=stat)

    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax.set_xlabel("Budget", color=S.INK_LABEL)
    ax.set_ylabel("CVaR regret", color=S.INK_LABEL)
    S.panel_title(ax, "Robot Push")
    S.nice_log_yaxis(ax)
    fig.tight_layout()                           # legend-less panel; shared legend saved separately
    os.makedirs(outdir, exist_ok=True)
    stem = f"{outdir}/pushing_lv_bo_vs_baselines{suffix}{S.smooth_tag()}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=190, bbox_inches="tight", facecolor=S.SURFACE)
    plt.close(fig)
    print(f"wrote {stem}.png / .pdf")


if __name__ == "__main__":
    S.apply_rc()
    if not glob.glob(f"{DIR}/*.pkl"):
        raise SystemExit(f"no data in {DIR}")
    for rule in RULES:
        outdir = f"{_FIGROOT}/{rule}"
        print(f"\n########## recommender = {rule}  ->  {outdir}/")
        for S.SMOOTH_W in (1, 3):        # raw + moving-average(3) variants side by side
            fig_regret(rule, outdir, "mean")
            fig_regret(rule, outdir, "median")
        S.SMOOTH_W = 1
        S.legend_panel(S.OURS_HEADLINE, _present(BASE_METHODS),
                       f"{outdir}/pushing_lv_legend")
        if os.path.exists(f"{outdir}/pushing_lv_legend.png"):
            os.remove(f"{outdir}/pushing_lv_legend.png")   # keep pdf-only, mirrors others
