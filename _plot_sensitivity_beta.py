"""Beta-sensitivity figure: median final regret vs beta, and elim/survivors vs beta.

Saves to figures_paper/sensitivity_beta.{pdf,png}.
"""
from __future__ import annotations

import glob
import os
import pickle
import sys
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Box2D stub
_b2d = types.ModuleType("Box2D")
_b2d.b2 = types.ModuleType("Box2D.b2")
sys.modules["Box2D"] = _b2d
sys.modules["Box2D.b2"] = _b2d.b2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _plot_style as S  # noqa: E402

ORACLE = 1.523380
BETAS = [1, 3, 9]
K_FULL = 27   # fixed pool size for beta sweep
METHODS = ["rho_ucb_mle", "transfer_select_ucb", "transfer_ucb"]

COL = {
    "rho_ucb_mle":         "#909090",
    "transfer_select_ucb": S.C["transfer_select_ucb"],
    "transfer_ucb":        S.C["transfer_ucb"],
}
LAB = {
    "rho_ucb_mle":         "MLE-UCB",
    "transfer_select_ucb": "CV-UCB (select)",
    "transfer_ucb":        "HE-CV-UCB (ours)",
}
MK = {
    "rho_ucb_mle":         "s",
    "transfer_select_ucb": "o",
    "transfer_ucb":        "^",
}
LW = {
    "rho_ucb_mle":         S.LW_BASE,
    "transfer_select_ucb": S.LW_BASE,
    "transfer_ucb":        S.LW_HERO,
}


def _load(beta, method):
    d = f"results/exp_reactor_beta_sweep_b{beta}/reactor_runaway_bo"
    finals, elims, survs = [], [], []
    for p in sorted(glob.glob(f"{d}/{method}_seed*.pkl")):
        r = pickle.load(open(p, "rb"))
        traj = np.array([float(v) for v in r.incumbent_true_cvar]) - ORACLE
        finals.append(traj[-1])
        eh = getattr(r, "elim_history", [])
        elims.append(len(eh) if isinstance(eh, list) else 0)
        ts = getattr(r, "theta_surv", [])
        survs.append(len(ts) if isinstance(ts, list) else K_FULL)
    return np.array(finals), np.array(elims), np.array(survs)


def _stats(arr):
    if len(arr) == 0:
        return np.nan, np.nan, np.nan
    return float(np.median(arr)), float(np.percentile(arr, 25)), float(np.percentile(arr, 75))


S.apply_rc()
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
fig.patch.set_facecolor(S.SURFACE)

for ax in axes:
    S.style_ax(ax)

ax_final, ax_elim = axes
x = np.array(BETAS)

# --- left panel: final regret vs beta ---
for m in METHODS:
    meds, los, his = [], [], []
    for b in BETAS:
        fin, _, _ = _load(b, m)
        med, lo, hi = _stats(fin)
        meds.append(med); los.append(lo); his.append(hi)
    meds, los, his = np.array(meds), np.array(los), np.array(his)
    col = COL[m]; lw = LW[m]; mk = MK[m]; lab = LAB[m]
    ax_final.plot(x, meds, color=col, lw=lw, marker=mk, ms=7, label=lab, zorder=3,
                  markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.6)
    ax_final.fill_between(x, los, his, color=col,
                          alpha=S.A_HERO if m == "transfer_ucb" else S.A_BASE, lw=0)

ax_final.set_xscale("log")
ax_final.set_xticks(BETAS)
ax_final.set_xticklabels([str(b) for b in BETAS])
ax_final.set_xlabel(r"$\beta$ (UCB coefficient)", labelpad=4)
ax_final.set_ylabel("final CVaR regret (median ± IQR)", labelpad=4)
S.panel_title(ax_final, r"Final regret vs. $\beta$")

# log y
pos_vals = [_stats(_load(b, m)[0])[0] for b in BETAS for m in METHODS]
pos_vals = [v for v in pos_vals if v > 0 and not np.isnan(v)]
if pos_vals:
    ax_final.set_ylim(bottom=max(min(pos_vals) * 0.4, S.FLOOR))
    S.nice_log_yaxis(ax_final)

# --- right panel: elim fired + survivors for ours only ---
elim_meds, elim_los, elim_his = [], [], []
surv_meds, surv_los, surv_his = [], [], []
for b in BETAS:
    _, elim, surv = _load(b, "transfer_ucb")
    me, le, he = _stats(elim)
    ms, ls, hs = _stats(surv)
    elim_meds.append(me); elim_los.append(le); elim_his.append(he)
    surv_meds.append(ms); surv_los.append(ls); surv_his.append(hs)

elim_col = S.C["transfer_ucb"]
surv_col = "#009E73"   # S.HERO -- green for survivors

ax_elim.plot(x, elim_meds, color=elim_col, lw=S.LW_HERO, marker="v", ms=7,
             label=f"experts eliminated", zorder=3,
             markerfacecolor=elim_col, markeredgecolor="white", markeredgewidth=0.6)
ax_elim.fill_between(x, elim_los, elim_his, color=elim_col, alpha=S.A_HERO, lw=0)

ax_elim.plot(x, surv_meds, color=surv_col, lw=S.LW_HERO, marker="^", ms=7,
             label=f"survivors (of {K_FULL})", zorder=3, ls="--",
             markerfacecolor=surv_col, markeredgecolor="white", markeredgewidth=0.6)
ax_elim.fill_between(x, surv_los, surv_his, color=surv_col, alpha=S.A_HERO, lw=0)

# reference: pool size
ax_elim.axhline(K_FULL, color=S.SPINE, lw=1.0, ls=":", zorder=0, label=f"pool size K={K_FULL}")

ax_elim.set_xscale("log")
ax_elim.set_xticks(BETAS)
ax_elim.set_xticklabels([str(b) for b in BETAS])
ax_elim.set_xlabel(r"$\beta$ (UCB coefficient)", labelpad=4)
ax_elim.set_ylabel("expert count (median ± IQR)", labelpad=4)
ax_elim.set_ylim(bottom=0, top=K_FULL + 3)
S.panel_title(ax_elim, r"Elimination activity vs. $\beta$ (ours)")

ax_elim.legend(loc="center right", frameon=False, fontsize=9.5,
               labelcolor=S.INK, handlelength=1.8)

# shared legend above left panel
from matplotlib.lines import Line2D
handles = [
    Line2D([], [], color=COL[m], lw=LW[m], marker=MK[m], ms=7,
           markerfacecolor=COL[m], markeredgecolor="white", markeredgewidth=0.5,
           label=LAB[m])
    for m in METHODS
]
leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.28, 1.0),
                 ncol=1, frameon=False, fontsize=9.5, labelcolor=S.INK,
                 handlelength=2.0, columnspacing=1.2, borderaxespad=0)

fig.tight_layout(rect=[0, 0, 1, 0.93])

os.makedirs("figures_paper", exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"figures_paper/sensitivity_beta.{ext}", dpi=200,
                bbox_inches="tight", bbox_extra_artists=(leg,),
                facecolor=S.SURFACE)
plt.close(fig)
print("saved figures_paper/sensitivity_beta.pdf + .png")
