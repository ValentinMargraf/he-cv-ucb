"""Reactor BO-SOURCED pool @60, ALTERNATE RISK MEASURE = VaR_0.98 (--risk var).
Same experiment family as _plot_reactor_bo_b60.py (FAIR band, raw beta=3, xi=0.5),
but the recommender/objective is VaR rather than CVaR. Rendered into a dedicated
risk-measure subfolder figures_paper/var/ (with a per-recommender subdir inside,
mirroring the CVaR figures_paper/{medoid,borda,pessimistic}/ layout) so it sits
alongside (not on top of) the CVaR paper figures.

  figures_paper/var/{medoid,borda,pessimistic}/reactor_var_vs_baselines[_median][_smooth].png/.pdf
    Ours (HE-CV-UCB = azure hero, one line per recommender rule) vs the baselines
    (CV-UCB, CV-TS, BMA-UCB; CV-KG skipped -- not run for this risk sweep).
    Budget vs VaR regret, mean +-1 s.e. / median + IQR, raw + moving-average(3).
  figures_paper/var/{rule}/reactor_var_legend.pdf   shared legend per subdir.

Regret = incumbent_true_var - var_oracle (the field is still named
incumbent_true_cvar in BOResult; under --risk var it holds the true VaR). The
oracle is read from data/oracle_cache/reactor_target9_var_alpha0.98.pkl.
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

DIR = "results/exp_reactor_bo_fair/reactor_runaway_bo_b60_var"
ORACLE_CACHE = "ccvar_bo/data/oracle_cache/reactor_target9_var_alpha0.98.pkl"
BASE_OUTDIR = "figures_paper/var"               # risk-measure folder; per-rule subdir inside
N_INIT = 16
RULES = ("medoid", "borda", "pessimistic")      # one subdir each, mirroring the CVaR figures

BASE_METHODS = ["transfer_select_ucb", "transfer_select_ts", "transfer_select_kg",
                "transfer_bma_ucb"]


def _oracle():
    return float(pickle.load(open(ORACLE_CACHE, "rb"))["true_cvar_oracle"])


def _present(methods):
    return [m for m in methods if glob.glob(f"{DIR}/{m}_seed*.pkl")]


def _load_traj(method, field):
    d = {}
    for f in glob.glob(f"{DIR}/{method}_seed*.pkl"):
        s = int(os.path.basename(f)[:-4].rsplit("_seed", 1)[1])
        r = pickle.load(open(f, "rb"))
        traj = getattr(r, field[0])[field[1]] if isinstance(field, tuple) else getattr(r, field)
        d[s] = [float(v) for v in traj]
    n = min(len(v) for v in d.values())
    return np.array([d[s][:n] for s in sorted(d)])


def fig_regret(rule, outdir):
    ORACLE = _oracle()
    base_methods = _present(BASE_METHODS)
    base = {m: _load_traj(m, "incumbent_true_cvar") for m in base_methods}
    ours = _present(S.OURS_HEADLINE)
    traj = {m: _load_traj(m, ("incumbent_cvar_by_rule", rule)) for m in ours}
    O = traj["transfer_ucb"]
    n = min([O.shape[1]] + [base[b].shape[1] for b in base])
    i0, x = S.budget_axis(n, N_INIT)             # keep the last SHOW_INIT init evals visible

    fig, ax = plt.subplots(figsize=S.FIGSIZE)
    S.style_ax(ax)
    S.bo_start_line(ax, N_INIT)
    for m in base_methods:
        S.band(ax, x, np.maximum(base[m][:, i0:n] - ORACLE, S.FLOOR), S.C[m],
               lw=S.LW_BASE, ls=S.DASH[m], marker=S.MARKER.get(m),
               alpha=S.A_BASE, floor=S.FLOOR, stat="mean")
    for m in [k for k in S.OURS_HEADLINE if k in traj]:
        S.band(ax, x, np.maximum(traj[m][:, i0:n] - ORACLE, S.FLOOR), S.C[m],
               lw=S.LW_HERO, alpha=S.A_HERO, floor=S.FLOOR, stat="mean")

    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    ax.set_xlabel("Budget", color=S.INK_LABEL)
    ax.set_ylabel("VaR regret", color=S.INK_LABEL)
    S.panel_title(ax, "Reactor (VaR)")
    S.nice_log_yaxis(ax)
    fig.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    stem = f"{outdir}/reactor_var_vs_baselines{S.smooth_tag()}"   # mean only, pdf only
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", facecolor=S.SURFACE)
    plt.close(fig)
    print(f"wrote {stem}.pdf")


if __name__ == "__main__":
    S.apply_rc()
    if not glob.glob(f"{DIR}/*.pkl"):
        raise SystemExit(f"no data in {DIR}")
    for rule in RULES:                  # one subdir per recommender, mean + pdf only
        outdir = f"{BASE_OUTDIR}/{rule}"
        print(f"\n########## risk = VaR, recommender = {rule}  ->  {outdir}/")
        for S.SMOOTH_W in (1, 3):        # raw + moving-average(3) variants
            fig_regret(rule, outdir)
        S.SMOOTH_W = 1
        S.legend_panel(S.OURS_HEADLINE, _present(BASE_METHODS),
                       f"{outdir}/reactor_var_legend")
        if os.path.exists(f"{outdir}/reactor_var_legend.png"):
            os.remove(f"{outdir}/reactor_var_legend.png")   # pdf-only
