"""SPEAR K-cluster transfer paper figures, shared house style (_plot_style.py):
colour = ours variant vs baseline, ours solid + banded, baselines dashed lines.
One panel per target cluster, mean±1 s.e. and median+IQR versions.

Story (t1): select/bma COMMIT to a pool expert that TIMES OUT -> ours captures
the headroom. Elimination is INERT here (tail ≈ legacy), so the two ours lines
overlap; where they diverge (t1) they split.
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

N_INIT = 40
# transfer_select_kg is included where it has been run; _draw_panel / fig_one filter
# to baselines that actually have result pkls, so a target without KG omits it.
BASE_METHODS = ["transfer_select_ucb", "transfer_select_ts", "transfer_select_kg",
                "transfer_bma_ucb"]

# 20-seed mode (env PLOT_20SEEDS=1): only methods/panels with all 20 seeds
# (0-19); cap to those seeds; write into figures_paper/20seeds/{rule}/. Default off.
_S20 = bool(os.environ.get("PLOT_20SEEDS"))
_FIGROOT = "figures_paper/20seeds" if _S20 else "figures_paper"
_REQ = 20 if _S20 else 1


def _has_req(D, m):
    return len([f for f in glob.glob(f"{D}/{m}_seed*.pkl")
                if int(os.path.basename(f)[:-4].rsplit("_seed", 1)[1]) < 20]) >= _REQ


def _cdir(t):
    return f"results/exp_spear_cluster_uniform/spear_cluster_tr_{t}"


def _load_d(D, method, field):
    d = {}
    for f in glob.glob(f"{D}/{method}_seed*.pkl"):
        s = int(os.path.basename(f)[:-4].rsplit("_seed", 1)[1])
        if _S20 and s >= 20:
            continue
        r = pickle.load(open(f, "rb"))
        traj = getattr(r, field[0])[field[1]] if isinstance(field, tuple) else getattr(r, field)
        d[s] = [float(v) for v in traj]
    n = min(len(v) for v in d.values())
    return np.array([d[s][:n] for s in sorted(d)])


def _oracle_d(D):
    return min(float(getattr(pickle.load(open(f, "rb")), "incumbent_true_cvar")[-1])
               for f in glob.glob(f"{D}/*.pkl"))


def _lw_alpha(m):
    """canonical line-weight + band opacity for an ours variant."""
    if m == "transfer_ucb":
        return S.LW_HERO, S.A_HERO
    if m in ("transfer_ucb_ru_elim", "transfer_ucb_tail"):
        return S.LW_HERO, 0.10
    return 2.1, S.A_SEC


def _draw_panel(ax, D, ours, stat="mean", rule="borda", ymin=None, title="SPEAR"):
    ORA = _oracle_d(D)
    S.style_ax(ax)
    S.bo_start_line(ax, N_INIT)
    bases = [m for m in BASE_METHODS if _has_req(D, m)]
    ours = [m for m in ours if _has_req(D, m)]   # skip ours w/o (enough) data
    base = {m: _load_d(D, m, "incumbent_true_cvar") for m in bases}
    traj = {m: _load_d(D, m, ("incumbent_cvar_by_rule", rule)) for m in ours}
    n = min([traj[k].shape[1] for k in traj] + [base[b].shape[1] for b in base])
    i0, x = S.budget_axis(n, N_INIT)                 # keep the last SHOW_INIT init evals visible
    for m in bases:      # baselines: recessive solid grey lines (marker-tagged)
        S.band(ax, x, np.maximum(base[m][:, i0:n] - ORA, S.FLOOR), S.C[m],
               lw=S.LW_BASE, ls=S.DASH[m], marker=S.MARKER.get(m),
               alpha=S.A_BASE, floor=S.FLOOR, stat=stat)
    # ours: secondary first, tail (hero) last on top; each with a band
    for m in [k for k in ours if k != "transfer_ucb_tail"] + \
             [k for k in ours if k == "transfer_ucb_tail"]:
        lw, a = _lw_alpha(m)
        S.band(ax, x, np.maximum(traj[m][:, i0:n] - ORA, S.FLOOR), S.C[m],
               lw=lw, alpha=a, floor=S.FLOOR, stat=stat)
    if ymin is not None:          # clip the y-axis floor BEFORE nice_log_yaxis picks ticks
        ax.set_ylim(bottom=ymin)
    S.nice_log_yaxis(ax)
    ax.set_xlabel("Budget", color=S.INK_LABEL)
    ax.set_ylabel("CVaR regret", color=S.INK_LABEL)
    S.panel_title(ax, title)


def fig_one(D, t, stem, outdir, rule="borda", ymin=None, *,
            stats=("mean", "median"), exts=("png", "pdf")):
    """Draw one target panel with the ``rule`` recommender into ``outdir``.
    Filename: ``{outdir}/{stem}_{stat}{smooth_tag}.{ext}``."""
    if not glob.glob(f"{D}/*.pkl"):
        print(f"skip {stem}: no data in {D}")
        return
    if not any(_has_req(D, m) for m in BASE_METHODS + list(S.OURS_HEADLINE)):
        print(f"skip {stem}: no method has {_REQ} seeds in {D}")
        return
    for stat in stats:
        fig, ax = plt.subplots(figsize=S.FIGSIZE)
        _draw_panel(ax, D, S.OURS_HEADLINE, stat, rule, ymin)   # legend-less; shared legend saved separately
        fig.tight_layout()
        os.makedirs(outdir, exist_ok=True)
        out = f"{outdir}/{stem}_{stat}{S.smooth_tag()}"
        for ext in exts:
            fig.savefig(f"{out}.{ext}", dpi=190, bbox_inches="tight", facecolor=S.SURFACE)
        plt.close(fig)
        print(f"wrote {out}.{'/'.join(exts)}")


# spear panels to render, one per (target).  For now: the 3-kernel BO-sourced @120
# pool only (bo120k3), medians only, pdf only -- into a per-recommender subfolder.
def _panel_specs():
    bo120k3 = lambda t: f"results/exp_spear_cluster_bo/spear_cluster_bo120k3_tr_{t}"
    bo300k3 = lambda t: f"results/exp_spear_cluster_bo/spear_cluster_bo300k3_tr_{t}"
    return [
        (bo120k3("t1"), "t1", "spear_t1_bo120k3", 20),
        (bo120k3("t5"), "t5", "spear_t5_bo120k3", None),
        (bo300k3("t1"), "t1", "spear_t1_bo300k3", None),   # appendix (per-rule grid)
        (bo300k3("t5"), "t5", "spear_t5_bo300k3", None),   # current main-paper panel
    ]


RULES = ("medoid", "borda", "pessimistic")   # one subfolder per recommender (mirrors push)


if __name__ == "__main__":
    S.apply_rc()
    for S.SMOOTH_W in (1, 3):        # raw + moving-average(3) variants side by side
        for rule in RULES:           # per-recommender subfolders: figures_paper/{rule}/
            for D, t, stem, ymin in _panel_specs():
                fig_one(D, t, stem, f"{_FIGROOT}/{rule}", rule=rule, ymin=ymin,
                        stats=("mean",), exts=("pdf",))   # mean +- 1 SEM
    S.SMOOTH_W = 1
    # one shared legend per subfolder (tail/legacy vs the baselines).
    for rule in RULES:
        S.legend_panel(S.OURS_HEADLINE, BASE_METHODS, f"figures_paper/{rule}/spear_legend")
