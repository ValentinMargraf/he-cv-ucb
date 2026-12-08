"""RQ1 figure in the exact style of the submitted paper's figure_algo_validation_3panel.pdf
(ported from cvar_theory_validation.ipynb, cell 18), fed with rq1_rkhs_run.py results.

Panels: (1) truth f(x,w) with x*_CVaR; (2) true CVaR of the recommended x (default, as in the
paper) or average cumulative regret R_t/t (--metric cum); (3) elimination lanes, one per seed and
candidate (line ends at elimination time; open '>' = survives the horizon).

Usage: python rq1_rkhs_plot_paper.py results/rq1_rkhs_s10_T150.npz --calib beta3|theory
       [--metric cvar|cum] [--panels 2|3]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import _plot_style as S  # noqa: E402

S.apply_rc()
PALETTE = {"truth": "#1a1a1a", "good": "#0072B2", "bad_mid": "#E69F00", "bad_hi": "#D55E00",
           "method": "#009E73"}
SMOOTH_WINDOW = 3


def moving_average(x, window=SMOOTH_WINDOW):
    x = np.asarray(x, dtype=float)
    cs = np.cumsum(x, axis=-1)
    out = np.empty_like(x)
    for i in range(x.shape[-1]):
        lo = max(0, i - window + 1)
        out[..., i] = (cs[..., i] - (cs[..., lo - 1] if lo > 0 else 0.0)) / (i - lo + 1)
    return out


def _thin(ax, lw=0.7, length=3):
    for sp in ax.spines.values():
        sp.set_linewidth(lw)
    ax.tick_params(width=lw, length=length)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--calib", default="beta3", choices=["beta3", "theory"])
    ap.add_argument("--metric", default="cvar", choices=["cvar", "cum"])
    ap.add_argument("--panels", type=int, default=3, choices=[2, 3])
    a = ap.parse_args()
    d = np.load(a.npz, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    c = a.calib
    THETA_W = list(meta["THETA_W"])
    ORACLE_W = THETA_W[0]
    MIS = THETA_W[1:]
    KEY = {THETA_W[0]: "oracle", THETA_W[1]: "mis_2", THETA_W[2]: "mis_8"}
    F, xg, wg, cv = d["FTRUE"], d["xg"], d["wg"], d["CV_TRUE"]
    cvar_opt, x_star, rng = float(cv.min()), float(xg[cv.argmin()]), float(meta["CV_RANGE"])
    T = d[f"{c}/he/r_inst"].shape[1]
    it = np.arange(1, T + 1)

    MEMBER_COLOR = {ORACLE_W: PALETTE["good"], MIS[0]: PALETTE["bad_mid"], MIS[1]: PALETTE["bad_hi"]}
    LABEL = {ORACLE_W: r"$\ell_w=%.2f$" % ORACLE_W}
    LABEL.update({ew: r"$\ell_w=%g$" % ew for ew in MIS})

    def curve(key):
        if a.metric == "cvar":
            return cvar_opt + d[f"{c}/{key}/r_simple"]
        return np.cumsum(d[f"{c}/{key}/r_inst"], 1) / it / rng * 100

    # ---- canvas (identical geometry to the paper figure) ----
    P = 1.35
    LEFT, CAX_GAP, CAX_W, MID_GAP, RIGHT = 0.78, 0.04, 0.10, 1.30, 0.30
    GAP3 = 0.78
    BOTTOM, TOP = 1.05, 0.30
    FIGW = LEFT + P + CAX_GAP + CAX_W + MID_GAP + P + RIGHT + ((GAP3 + P) if a.panels == 3 else 0)
    FIGH = BOTTOM + P + TOP
    fx = lambda v: v / FIGW
    fy = lambda v: v / FIGH
    X0C = LEFT + P + CAX_GAP
    X0R = X0C + CAX_W + MID_GAP
    X0E = X0R + P + GAP3

    with plt.rc_context({
        "font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
        "legend.fontsize": 13.5, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
        "ytick.major.width": 0.7, "lines.linewidth": 1.8, "legend.frameon": False,
        "legend.handlelength": 1.6, "legend.columnspacing": 1.0, "legend.handletextpad": 0.5,
        "savefig.bbox": None,
    }):
        fig = plt.figure(figsize=(FIGW, FIGH))
        axL = fig.add_axes([fx(LEFT), fy(BOTTOM), fx(P), fy(P)])
        axR = fig.add_axes([fx(X0R), fy(BOTTOM), fx(P), fy(P)])

        # --- panel 1: truth ---
        pcL = axL.pcolormesh(xg, wg, F.T, shading="gouraud", cmap="RdBu_r", rasterized=True)
        axL.axvline(x_star, color=PALETTE["truth"], ls=":", lw=0.8, alpha=0.7)
        axL.text(x_star, 1.02, r"$x^\star_{\mathrm{CVaR}}$", ha="center", va="bottom", fontsize=12,
                 color=S.INK, transform=axL.get_xaxis_transform())
        axL.set_xlabel(r"Design $x$", labelpad=2, color=S.INK_LABEL)
        axL.set_ylabel(r"Context $w$", labelpad=2, color=S.INK_LABEL)
        axL.set_xticks([0, 0.5, 1.0]); axL.set_yticks([0, 0.5, 1.0])
        axL.tick_params(color=S.AXIS, labelcolor=S.INK_LABEL, width=0.7, length=3)
        for sp in axL.spines.values():
            sp.set_color(S.AXIS); sp.set_linewidth(0.7)
        caxL = fig.add_axes([fx(X0C), fy(BOTTOM), fx(CAX_W), fy(P)])
        cbL = fig.colorbar(pcL, cax=caxL)
        vmin, vmax = pcL.get_clim()
        cbL.set_ticks([vmin, vmax]); cbL.set_ticklabels([f"{vmin:.1f}", f"{vmax:.1f}"])
        cbL.ax.tick_params(length=0, labelsize=11, labelcolor=S.INK_LABEL)
        cbL.set_label(r"$f(x,w)$", rotation=270, labelpad=18, color=S.INK_LABEL)

        # --- panel 2 ---
        S.style_ax(axR); _thin(axR); axR.tick_params(labelsize=12)

        def band(Y, color, label, lw=1.8, ls="-"):
            sm = moving_average(Y); m, s = sm.mean(0), sm.std(0)
            axR.plot(it, m, color=color, lw=lw, ls=ls, label=label)
            axR.fill_between(it, m - s, m + s, color=color, alpha=0.14, lw=0)

        for ew in MIS:
            band(curve(KEY[ew]), MEMBER_COLOR[ew], LABEL[ew], lw=1.4, ls="--")
        band(curve("oracle"), PALETTE["good"], LABEL[ORACLE_W])
        band(curve("he"), PALETTE["method"], "HE-CV-UCB", lw=S.LW_HERO - 0.8)
        axR.set_xlabel("BO Iter.", labelpad=2, color=S.INK_LABEL)
        axR.set_xlim(1, T)
        if a.metric == "cvar":
            axR.axhline(cvar_opt, color=PALETTE["truth"], ls="--", lw=1.0)
            axR.set_ylabel(r"True $\mathrm{CVaR}_\alpha$", labelpad=2, color=S.INK_LABEL)
            axR.set_ylim(cvar_opt - 0.05, cvar_opt + rng + 0.02)
            fig.canvas.draw()
            yl = axR.get_ylim(); tol = 0.08 * (yl[1] - yl[0])
            kept = [(t, l.get_text()) for t, l in zip(axR.get_yticks(), axR.get_yticklabels())
                    if abs(t - cvar_opt) > tol and yl[0] <= t <= yl[1]]
            kept.append((cvar_opt, "Opt.")); kept.sort()
            axR.set_yticks([t for t, _ in kept]); axR.set_yticklabels([l for _, l in kept])
            axR.set_ylim(yl)
        else:
            axR.set_ylabel(r"$R_t/t$ (%)", labelpad=2, color=S.INK_LABEL)
            axR.set_ylim(bottom=0)

        # --- panel 3: elimination lanes ---
        if a.panels == 3:
            axE = fig.add_axes([fx(X0E), fy(BOTTOM), fx(P), fy(P)])
            S.style_ax(axE); _thin(axE); axE.grid(False, axis="y"); axE.tick_params(labelsize=12)
            for mi, ew in enumerate(THETA_W):
                A = d[f"{c}/he/alive_{ew:g}"].astype(bool)
                nsd = A.shape[0]; lane_h = 0.70 / nsd
                hits = []
                for si in range(nsd):
                    y = mi + (si - (nsd - 1) / 2) * lane_h
                    dead = np.flatnonzero(~A[si])
                    if dead.size:
                        t_e = int(it[dead[0]]); hits.append(t_e)
                        axE.plot([1, t_e], [y, y], color=MEMBER_COLOR[ew], lw=1.4, alpha=0.9,
                                 solid_capstyle="round")
                        axE.plot([t_e], [y], marker="v", ms=4.2, color=MEMBER_COLOR[ew],
                                 mec="white", mew=0.5, zorder=3)
                    else:
                        axE.plot([1, T], [y, y], color=MEMBER_COLOR[ew], lw=1.4, alpha=0.9,
                                 solid_capstyle="round")
                        axE.plot([T], [y], marker=">", ms=4.0, color="white",
                                 mec=MEMBER_COLOR[ew], mew=0.9, zorder=3)
                if hits:
                    med = float(np.median(hits))
                    axE.plot([med, med], [mi - 0.40, mi + 0.40], color=MEMBER_COLOR[ew], lw=0.8,
                             ls=":", alpha=0.9)
                    print(f"  ell_w={ew:g}: eliminated {len(hits)}/{nsd}, median t={med:g}")
                else:
                    print(f"  ell_w={ew:g}: never eliminated")
            axE.set_yticks(range(len(THETA_W)))
            axE.set_yticklabels([LABEL[ew] for ew in THETA_W], fontsize=11.5)
            axE.set_xlabel("BO Iter.", labelpad=2, color=S.INK_LABEL)
            axE.set_xlim(1, T); axE.set_ylim(-0.55, len(THETA_W) - 0.45)
            axE.grid(True, axis="x", color=S.GRID, lw=0.7); axE.set_axisbelow(True)
            for sp in ("top", "right", "left"):
                axE.spines[sp].set_visible(False)
            axE.tick_params(axis="y", length=0)

        h, l = axR.get_legend_handles_labels()
        leg = fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=4,
                         borderaxespad=0.1, labelcolor=S.INK)
        for t in leg.get_texts():
            t.set_fontweight("medium")
        out = HERE / f"figure_rq1_paperstyle_{c}_{a.metric}_{a.panels}panel"
        fig.savefig(f"{out}.pdf")
        fig.savefig(f"{out}.png", dpi=200)
    print("saved", out)


if __name__ == "__main__":
    main()
