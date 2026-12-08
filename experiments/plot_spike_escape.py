"""Plot the spike-testbed escape figures from the spike_escape gate results.

Reads results/spike_escape/spike_escape_K{K}.pkl (produced by
experiments/spike_escape_gate.py -- MERGE-based, so it holds whatever methods have
been run) and writes TWO separate paper figures to ccvar_bo/figures_paper/:
  spike_cvar_k{K}.pdf/.png    -- incumbent true CVaR_0.9 vs budget (linear)
  spike_regret_k{K}.pdf/.png  -- simple regret (CVaR - optimal) vs budget (log-y)
Shared house style comes from ccvar_bo/_plot_style.py (same colours / labels /
spines / bands / split legend as the reactor + spear paper figures). Methods
present in the pickle get plotted; escape counts (final CVaR < ESCAPE_THRESH) are
printed to stdout.

Usage:
    cd ccvar_bo && python experiments/plot_spike_escape.py            # K=8
    cd ccvar_bo && python experiments/plot_spike_escape.py --K 8
"""
from __future__ import annotations

import argparse
import os
import sys

import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import _plot_style as S   # noqa: E402  (shared house style; ccvar_bo/ on path)

ESCAPE_THRESH = 0.2   # final CVaR below this => escaped the trap (matches the gate)

# Spike panels are a touch smaller than the shared house FIGSIZE -- slightly
# narrower, and noticeably shorter -- so they sit more compactly in the paper.
FIGSIZE = (5.1, 3.0)

# ours line (hero, drawn LAST on top) + baselines. Colours/labels canonical (from
# _plot_style); whichever are present in the pickle get plotted. The paper shows
# the single azure HE-CV-UCB line here -- the tail-elim and RU variants are not
# plotted for the spike figure.
OURS = ["transfer_ucb"]
BASE = ["transfer_select_ucb", "transfer_select_ts", "transfer_select_kg", "transfer_bma_ucb"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--results", type=str, default="results/spike_escape")
    ap.add_argument("--out", type=str, default="figures_paper")
    ap.add_argument("--stat", type=str, default="mean", choices=["mean", "median"])
    ap.add_argument("--rule", type=str, default="medoid",
                    choices=["medoid", "pessimistic", "borda"],
                    help="recommender rule for the ours-methods (baselines have no "
                         "rule split and always use their single trajectory).")
    ap.add_argument("--yscale", type=str, default="log", choices=["log", "linear"],
                    help="y-scale for the regret panel; 'linear' tones down the "
                         "multi-decade log cliff into a smooth drop-to-zero.")
    args = ap.parse_args()

    S.apply_rc()
    with open(os.path.join(args.results, f"spike_escape_K{args.K}.pkl"), "rb") as f:
        D = pickle.load(f)
    meta, runs = D["meta"], D["runs"]
    OPT, TRAP, NINIT = meta["cvar_opt"], meta["cvar_trap"], meta["n_init"]
    present = {mm for mm, _ in runs}
    ours = [m for m in OURS if m in present]
    base = [m for m in BASE if m in present]
    if not (ours or base):
        raise SystemExit(f"no known methods in {args.results}/spike_escape_K{args.K}.pkl "
                         f"(found {sorted(present)})")

    def traj(rec: dict) -> list:
        # ours-methods log every rule in by_rule; use the requested rule when it is
        # present, else fall back to inc_cvar (baselines: single recommender only).
        return rec.get("by_rule", {}).get(args.rule) or rec["inc_cvar"]

    def stack(m: str) -> np.ndarray:
        seeds = sorted(s for mm, s in runs if mm == m)
        return np.array([traj(runs[(m, s)]) for s in seeds])

    def lw(m: str) -> float:
        return S.LW_HERO if m == "transfer_ucb" else 2.1

    def alpha(m: str) -> float:
        return S.A_HERO

    N = len({s for _, s in runs})
    x = np.arange(1, stack((ours + base)[0]).shape[1] + 1)
    os.makedirs(args.out, exist_ok=True)

    def draw_series(ax, transform, floor=None):
        # baselines first (dashed, faint band), then ours (solid, hero last on top)
        for m in base:
            S.band(ax, x, transform(stack(m)), S.C[m], lw=S.LW_BASE, ls=S.DASH[m],
                   marker=S.MARKER.get(m), alpha=S.A_BASE, floor=floor, stat=args.stat)
        for m in ours:
            S.band(ax, x, transform(stack(m)), S.C[m], lw=lw(m), alpha=alpha(m),
                   floor=floor, stat=args.stat)

    rule_suffix = "" if args.rule == "medoid" else f"_{args.rule}"
    stat_suffix = "" if args.stat == "mean" else "_median"
    suffix = rule_suffix + stat_suffix

    # --- Figure 1: CVaR (linear) ---------------------------------------------
    # method curves only -- no CVaR-optimal / trap reference lines, no init marker.
    fig, ax = plt.subplots(figsize=FIGSIZE)
    S.style_ax(ax)
    draw_series(ax, lambda A: A)
    ax.set_xlim(x[0], x[-1])
    ax.set_xlabel("Budget", color=S.INK_LABEL)
    ax.set_ylabel("CVaR", color=S.INK_LABEL)
    S.panel_title(ax, "Spike")
    legs = S.legend_right(ax, ours, base)    # legend to the right of the spike panel
    fig.tight_layout()
    stem = os.path.join(args.out, f"spike_cvar_k{args.K}{suffix}")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=190, bbox_inches="tight",
                    bbox_extra_artists=legs, facecolor=S.SURFACE)
    plt.close(fig)

    # --- Figure 2: CVaR regret (log by default; linear tones down the cliff) --
    is_log = args.yscale == "log"
    fig, ax = plt.subplots(figsize=FIGSIZE)
    S.style_ax(ax)
    ax.axvline(NINIT, color=S.SPINE, ls=":", lw=1, zorder=0)
    if is_log:   # clamp to a floor so the log axis has a finite bottom
        draw_series(ax, lambda A: np.maximum(A - OPT, S.FLOOR), floor=S.FLOOR)
        S.nice_log_yaxis(ax)
    else:        # linear: true regret to 0, no floor clamp / no decade cliff
        draw_series(ax, lambda A: np.maximum(A - OPT, 0.0))
        ax.set_ylim(bottom=0.0)
    ax.set_xlim(x[0], x[-1])
    ax.set_xlabel("Budget", color=S.INK_LABEL)
    ax.set_ylabel("CVaR regret", color=S.INK_LABEL)
    S.panel_title(ax, "Spike")
    legs = S.legend_right(ax, ours, base)    # legend to the right of the spike panel
    fig.tight_layout()
    scale_tag = "" if is_log else "_linear"
    stem = os.path.join(args.out, f"spike_regret_k{args.K}{suffix}{scale_tag}")
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=190, bbox_inches="tight",
                    bbox_extra_artists=legs, facecolor=S.SURFACE)
    plt.close(fig)

    escapes = ", ".join(
        f"{m}:{int((stack(m)[:, -1] < ESCAPE_THRESH).sum())}/{stack(m).shape[0]}"
        for m in ours + base)
    print(f"seeds {N} | stat {args.stat} | methods {ours + base}")
    print(f"escapes (final CVaR < {ESCAPE_THRESH}): {escapes}")
    print(f"saved {args.out}/spike_cvar_k{args.K}{suffix}.pdf/.png and "
          f"spike_regret_k{args.K}{suffix}{scale_tag}.pdf/.png")


if __name__ == "__main__":
    main()
