"""K-sensitivity figure: median final regret and AUC regret vs pool size K.

Saves to figures_paper/sensitivity_k.{pdf,png}.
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

# Box2D stub (not installed locally)
_b2d = types.ModuleType("Box2D")
_b2d.b2 = types.ModuleType("Box2D.b2")
sys.modules["Box2D"] = _b2d
sys.modules["Box2D.b2"] = _b2d.b2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _plot_style as S  # noqa: E402

ORACLE = 1.523380
K_VALS = [3, 9, 18, 27]
METHODS = ["rho_ucb_mle", "transfer_select_ucb", "transfer_ucb"]

# colors / labels / weights
COL = {
    "rho_ucb_mle":       "#909090",
    "transfer_select_ucb": S.C["transfer_select_ucb"],
    "transfer_ucb":        S.C["transfer_ucb"],
}
LAB = {
    "rho_ucb_mle":       "MLE-UCB",
    "transfer_select_ucb": "CV-UCB (select)",
    "transfer_ucb":        "HE-CV-UCB (ours)",
}
MK = {
    "rho_ucb_mle":       "s",
    "transfer_select_ucb": "o",
    "transfer_ucb":        "^",
}
LW = {
    "rho_ucb_mle":       S.LW_BASE,
    "transfer_select_ucb": S.LW_BASE,
    "transfer_ucb":        S.LW_HERO,
}


def _load(k, method):
    d = f"results/exp_reactor_k_sweep/reactor_runaway_bo_k{k}"
    finals, aucs, elims = [], [], []
    for p in sorted(glob.glob(f"{d}/{method}_seed*.pkl")):
        r = pickle.load(open(p, "rb"))
        traj = np.array([float(v) for v in r.incumbent_true_cvar]) - ORACLE
        finals.append(traj[-1])
        aucs.append(float(np.mean(traj)))
        eh = getattr(r, "elim_history", [])
        elims.append(len(eh) if isinstance(eh, list) else 0)
    return np.array(finals), np.array(aucs), np.array(elims)


def _stats(arr):
    med = float(np.median(arr))
    lo = float(np.percentile(arr, 25))
    hi = float(np.percentile(arr, 75))
    return med, lo, hi


S.apply_rc()
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
fig.patch.set_facecolor(S.SURFACE)

for ax in axes:
    S.style_ax(ax)

ax_final, ax_auc = axes

x = np.array(K_VALS)

for m in METHODS:
    meds_f, los_f, his_f = [], [], []
    meds_a, los_a, his_a = [], [], []
    meds_e = []
    for k in K_VALS:
        fin, auc, elim = _load(k, m)
        if len(fin) == 0:
            continue
        mf, lf, hf = _stats(fin)
        ma, la, ha = _stats(auc)
        meds_f.append(mf); los_f.append(lf); his_f.append(hf)
        meds_a.append(ma); los_a.append(la); his_a.append(ha)
        meds_e.append(float(np.median(elim)))

    kx = np.array(K_VALS[:len(meds_f)])
    col = COL[m]; lw = LW[m]; mk = MK[m]; lab = LAB[m]

    # left: final regret
    ax_final.plot(kx, meds_f, color=col, lw=lw, marker=mk, ms=7,
                  label=lab, zorder=3,
                  markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.6)
    ax_final.fill_between(kx, los_f, his_f, color=col, alpha=S.A_HERO if m == "transfer_ucb" else S.A_BASE, lw=0)

    # right: AUC regret
    ax_auc.plot(kx, meds_a, color=col, lw=lw, marker=mk, ms=7,
                label=lab, zorder=3,
                markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.6)
    ax_auc.fill_between(kx, los_a, his_a, color=col, alpha=S.A_HERO if m == "transfer_ucb" else S.A_BASE, lw=0)

# secondary axis: elim count for transfer_ucb on the AUC panel
elim_meds = []
for k in K_VALS:
    _, _, elim = _load(k, "transfer_ucb")
    elim_meds.append(float(np.median(elim)) if len(elim) else 0)

ax2 = ax_auc.twinx()
ax2.plot(x, elim_meds, color=S.C["transfer_ucb"], lw=1.4, ls="--",
         marker="v", ms=6, zorder=2, alpha=0.7,
         markerfacecolor=S.C["transfer_ucb"], markeredgecolor="white", markeredgewidth=0.5,
         label="elim fired (ours)")
ax2.set_ylabel("experts eliminated (median)", color=S.C["transfer_ucb"],
               fontsize=9, labelpad=4)
ax2.tick_params(axis="y", labelcolor=S.C["transfer_ucb"], labelsize=9, colors=S.C["transfer_ucb"])
ax2.spines["right"].set_color(S.C["transfer_ucb"])
ax2.spines["right"].set_alpha(0.5)
for sp in ("top", "left", "bottom"):
    ax2.spines[sp].set_visible(False)
ax2.set_ylim(bottom=0)

# formatting
for ax in [ax_final, ax_auc]:
    ax.set_xticks(K_VALS)
    ax.set_xticklabels([str(k) for k in K_VALS])
    ax.set_xlabel("pool size K", labelpad=4)

ax_final.set_ylabel("final CVaR regret (median ± IQR)", labelpad=4)
ax_auc.set_ylabel("AUC CVaR regret (median ± IQR)", labelpad=4)

S.panel_title(ax_final, "Final regret vs. K")
S.panel_title(ax_auc, "AUC regret vs. K")

# log y on final regret
pos_data_f = [v for k in K_VALS for m in METHODS
              for v in [_stats(_load(k, m)[0])[0]] if v > 0]
if pos_data_f:
    ax_final.set_ylim(bottom=max(min(pos_data_f) * 0.5, S.FLOOR))
    S.nice_log_yaxis(ax_final)

# shared legend above both panels
from matplotlib.lines import Line2D
handles = [
    Line2D([], [], color=COL[m], lw=LW[m], marker=MK[m], ms=7,
           markerfacecolor=COL[m], markeredgecolor="white", markeredgewidth=0.5,
           label=LAB[m])
    for m in METHODS
] + [
    Line2D([], [], color=S.C["transfer_ucb"], lw=1.4, ls="--", marker="v", ms=6,
           alpha=0.7, markerfacecolor=S.C["transfer_ucb"], markeredgecolor="white",
           markeredgewidth=0.5, label="elim fired (ours)")
]
leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                 ncol=4, frameon=False, fontsize=9.5, labelcolor=S.INK,
                 handlelength=2.0, columnspacing=1.2, borderaxespad=0)

fig.tight_layout(rect=[0, 0, 1, 0.93])

os.makedirs("figures_paper", exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"figures_paper/sensitivity_k.{ext}", dpi=200,
                bbox_inches="tight", bbox_extra_artists=(leg,),
                facecolor=S.SURFACE)
plt.close(fig)
print("saved figures_paper/sensitivity_k.pdf + .png")
