"""Ablation figures: HOW the credal pool is pruned, and WHICH expert each method
commits to -- for reactor (elim fires) and spear (elim inert). Companion to the
push-goal pool-size figure; same house style (_plot_style.py).

Two figure types, written to figures_paper/ablation/:

  FIG A  {stem}_pool_size.(png|pdf)
    Surviving credal-pool size over BO iterations, per ours elim rule
    (tail + legacy). reactor: real decay; spear: FLAT (elim inert) -- annotated
    "0 eliminations" so the flatness reads as a finding, not a bug.

  FIG B  {stem}_commit_heatmap.(png|pdf)
    rows = methods, cols = pool experts, cell = fraction of BO iterations (pooled
    over seeds) that method committed to that expert. Sequential single-hue ramp
    (magnitude); method identity lives in the row LABEL (text), not colour.
    MLE-analog select rows (CV-UCB/TS/KG each commit to the single best-evidence
    expert) + BMA argmax-weight vs ours' per-rule sources (medoid/pessimistic/
    borda) for BOTH tail and legacy elim. Shows select piling on 1-2 experts
    while ours spreads across survivors.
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
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _plot_style as S   # noqa: E402  (shared house style)

OUTDIR = "figures_paper/ablation"

# Seed cap (env PLOT_SEED_CAP): use only seeds 0..cap-1. Spike and pushing-LV have
# 20 seeds on disk while the reactor and SPEAR have 10, so the paper renders every
# figure at PLOT_SEED_CAP=10 to keep all reported results on the same seed set --
# matching _plot_pushing_lv_bo.py and the --cap of the significance scripts.
_SEED_CAP = int(os.environ.get("PLOT_SEED_CAP") or 0) or None


def _seed_glob(pattern):
    """glob for per-seed pkls, dropping seeds >= ``_SEED_CAP``."""
    files = glob.glob(pattern)
    if _SEED_CAP is None:
        return files
    return [f for f in files
            if int(os.path.basename(f)[:-4].rsplit("_seed", 1)[1]) < _SEED_CAP]

# one entry per paper target. pool0 is derived from the data (leave-one-out pool),
# but kept here as a sanity assertion.
# one entry per paper experiment. pool0 (initial pool size) is given explicitly
# where known -- elim can kill an expert before any recommender sources it, so
# deriving it from the expert-universe would undercount; falls back to len(U).
TARGETS = [
    dict(key="spike", stem="spike_k8", n_init=8, pool0=9,
         dir="results/exp_spike_elim/spike_k8",
         title="Spike escape (K=8, 9-expert pool)"),
    dict(key="reactor", stem="reactor_bo_b60", n_init=16, pool0=9,
         dir="results/exp_reactor_bo_fair/reactor_runaway_bo_b60",
         title="Reactor (BO experts @60)"),
    dict(key="robot_t1", stem="push_goal_b120_t1", n_init=36, pool0=5,
         dir="results/exp_push_goal_transfer_b120/push_goal_tr_bo_b120_t1",
         title="Robot Push t1 (BO experts @120)"),
    dict(key="robot_t3", stem="push_goal_b120_t3", n_init=36, pool0=5,
         dir="results/exp_push_goal_transfer_b120/push_goal_tr_bo_b120_t3",
         title="Robot Push t3 (BO experts @120)"),
    dict(key="pushing_lv", stem="pushing_lv_bo", n_init=10, pool0=8, cap=60,
         dir="results/exp_pushing_lv_tr_bo/pushing_lv_bo",
         title="Robot Push (pushing-LV, 8 BO experts @120)"),
    dict(key="spear_t1", stem="spear_t1_bo120k3", n_init=40,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo120k3_tr_t1",
         title="SPEAR t1 (3-kernel BO pool @120)"),
    dict(key="spear_t5", stem="spear_t5_bo120k3", n_init=40,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo120k3_tr_t5",
         title="SPEAR t5 (3-kernel BO pool @120)"),
]

# Pool-size ONLY (no commit-heatmap / no small-multiples) for the other spear BO
# settings, to compare how the elim rules prune as the snapshot budget (120->300)
# and kernel diversity (3-kernel k3 vs matern-only) change. These render a
# meaningful decay curve ONLY once transfer_ucb_ru_elim has been run on them --
# legacy elim is inert on every spear setting (0-2 kills / 10 seeds); the decay in
# the ablation is the ru_elim curve. Fill ru_elim first:
#   sbatch --export=ALL,BUDGET=300,K3=1 scripts/spear_ru_elim_bo.sbatch   # bo300k3
#   sbatch --export=ALL,BUDGET=120,K3=0 scripts/spear_ru_elim_bo.sbatch   # bo120 matern
#   sbatch --export=ALL,BUDGET=300,K3=0 scripts/spear_ru_elim_bo.sbatch   # bo300 matern
EXTRA_POOL_TARGETS = [
    dict(key="spear_t1_bo300k3", stem="spear_t1_bo300k3", n_init=40,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo300k3_tr_t1",
         title="SPEAR t1 (3-kernel BO pool @300)"),
    dict(key="spear_t5_bo300k3", stem="spear_t5_bo300k3", n_init=40,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo300k3_tr_t5",
         title="SPEAR t5 (3-kernel BO pool @300)"),
    dict(key="spear_t1_bo120m", stem="spear_t1_bo120_matern", n_init=40,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo120_tr_t1",
         title="SPEAR t1 (matern-only BO pool @120)"),
    dict(key="spear_t5_bo120m", stem="spear_t5_bo120_matern", n_init=40,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo120_tr_t5",
         title="SPEAR t5 (matern-only BO pool @120)"),
    dict(key="spear_t1_bo300m", stem="spear_t1_bo300_matern", n_init=40,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo300_tr_t1",
         title="SPEAR t1 (matern-only BO pool @300)"),
    dict(key="spear_t5_bo300m", stem="spear_t5_bo300_matern", n_init=40,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo300_tr_t5",
         title="SPEAR t5 (matern-only BO pool @300)"),
]

OURS_POOL = ["transfer_ucb"]  # legacy elim only (ru dropped: over-prunes/hurts on spear)
_ELIM_NAME = {"transfer_ucb": "legacy", "transfer_ucb_ru_elim": "ru"}

# The small-multiples pool-pruning line uses its OWN colour (a muted violet), NOT
# the ours-blue -- blue is reserved for the performance curves, so re-using it in
# the ablation would read as "that method's regret".
ELIM_COLOR = "#6A4C93"
SELECT_METHODS = ["transfer_select_ucb", "transfer_select_ts", "transfer_select_kg"]
RULES = ["medoid", "pessimistic", "borda"]

# sequential single-hue ramp: light surface -> deep slate. Magnitude only; CVD-safe
# by construction (one hue, monotone lightness), so no categorical validation needed.
CMAP = LinearSegmentedColormap.from_list("commit", [S.SURFACE, "#8fb8c4", "#1f3d47"])


def _load(f):
    return pickle.load(open(f, "rb"))


def _hlen(r):
    """# BO iterations for a run, robust to which recommender-trace attr exists."""
    for d in (getattr(r, "incumbent_src_by_rule", None),
              getattr(r, "incumbent_cvar_by_rule", None)):
        if d and d.get("borda"):
            return len(d["borda"])
    v = getattr(r, "incumbent_true_cvar", None)
    return len(v) if v is not None else 0


def _short(name):
    """'scale2@60' -> 'scale2', 'cl3@120' -> 'cl3' for compact tick labels."""
    return name.split("@")[0]


def _expert_universe(D):
    """Sorted pool-expert names referenced anywhere in this target's runs."""
    U = set()
    for m in SELECT_METHODS:
        for f in _seed_glob(f"{D}/{m}_seed*.pkl"):
            U |= set(_load(f).selected_expert_history)
    for m in OURS_POOL:
        for f in _seed_glob(f"{D}/{m}_seed*.pkl"):
            isr = _load(f).incumbent_src_by_rule
            for v in isr.values():
                U |= set(v)
    return sorted(U)


# ---------------------------------------------------------------- FIG A: pool size
def fig_pool(tgt, pool0, ours_pool=None):
    D = tgt["dir"]
    methods = [m for m in (ours_pool or OURS_POOL) if _seed_glob(f"{D}/{m}_seed*.pkl")]
    fig, ax = plt.subplots(figsize=S.FIGSIZE)
    S.style_ax(ax)
    kills_by_method, n_seeds = {}, 0
    for i, m in enumerate(methods):
        surv, kills = [], 0
        for f in sorted(_seed_glob(f"{D}/{m}_seed*.pkl")):
            r = _load(f)
            H = _hlen(r)
            if H == 0:
                continue
            killed_at = collections.Counter(e["iter"] for e in r.elim_history)
            kills += len(r.elim_history)
            cnt, row = pool0, []
            for it in range(1, H + 1):
                cnt -= killed_at.get(it, 0)
                row.append(cnt)
            surv.append(row)
        if not surv:
            continue
        kills_by_method[m], n_seeds = kills, max(n_seeds, len(surv))
        n = min(len(row) for row in surv)
        Y = np.array([row[:n] for row in surv])
        x = np.arange(1, n + 1) + tgt["n_init"]
        S.band(ax, x, Y, S.C[m], lw=S.LW_SEC, label=S.L[m])
        dy = 8 if i == 0 else -8      # stagger end-labels so near-equal finals don't overlap
        ax.annotate(f"{Y.mean(0)[-1]:.1f}", xy=(x[-1], Y.mean(0)[-1]), xytext=(6, dy),
                    textcoords="offset points", color=S.C[m], fontsize=10, va="center")
    ax.axhline(pool0, color=S.SPINE, lw=1, ls=":", zorder=0)
    ax.set_ylim(0, pool0 + 0.6)
    # "essentially inert" note when the pool barely moves (< half an expert lost on
    # average) -- spear: report the real totals rather than a bare "0".
    total_kills = sum(kills_by_method.values())
    if kills_by_method and total_kills <= max(1, n_seeds // 2):
        parts = ", ".join(
            f"{_ELIM_NAME.get(m, m)} {kills_by_method[m]}"
            for m in methods if m in kills_by_method)
        ax.text(0.5, 0.52, f"elimination essentially inert\n({parts} kills across "
                f"{n_seeds} seeds)", transform=ax.transAxes, ha="center", va="center",
                color=S.INK_MUTED, fontsize=12.5, style="italic")
    ax.set_xlabel(f"evaluations spent  ({tgt['n_init']} init + BO iterations)",
                  color=S.INK_MUTED)
    ax.set_ylabel(f"surviving credal-pool size  (of {pool0} experts)", color=S.INK_LABEL)
    ax.set_title(f"{tgt['title']}: how aggressively each rule prunes",
                 fontsize=12.5, color=S.INK, loc="left", pad=8)
    ax.legend(frameon=False, fontsize=11, loc="lower left", labelcolor=S.INK)
    fig.tight_layout()
    os.makedirs(OUTDIR, exist_ok=True)
    stem = f"{OUTDIR}/{tgt['stem']}_pool_size"
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=190, bbox_inches="tight", facecolor=S.SURFACE)
    plt.close(fig)
    print(f"wrote {stem}.png / .pdf")


# ------------------------------------------------------------ FIG B: commit heatmap
def _row_from_counter(counter, U):
    """Counter(expert -> #picks) -> fraction vector over U (sums to 1, or all-nan)."""
    tot = sum(counter.values())
    if tot == 0:
        return np.full(len(U), np.nan)
    return np.array([counter.get(u, 0) / tot for u in U])


def _select_row(D, m, U):
    c = collections.Counter()
    for f in _seed_glob(f"{D}/{m}_seed*.pkl"):
        c.update(_load(f).selected_expert_history)
    return _row_from_counter(c, U)


def _bma_row(D, U):
    """BMA has no hard pick; use the argmax-weight expert each iteration."""
    c = collections.Counter()
    for f in _seed_glob(f"{D}/transfer_bma_ucb_seed*.pkl"):
        for w in _load(f).bma_weight_history:      # list of {expert: weight}
            if w:
                c[max(w, key=w.get)] += 1
    return _row_from_counter(c, U)


def _ours_row(D, m, rule, U):
    c = collections.Counter()
    for f in _seed_glob(f"{D}/{m}_seed*.pkl"):
        c.update(_load(f).incumbent_src_by_rule.get(rule, []))
    return _row_from_counter(c, U)


def fig_commit(tgt, U):
    D = tgt["dir"]
    rows, labels, groups = [], [], []     # groups: 0 = baseline block, 1 = ours block

    for m in SELECT_METHODS:              # MLE-analog: single best-evidence expert
        if _seed_glob(f"{D}/{m}_seed*.pkl"):
            rows.append(_select_row(D, m, U)); labels.append(S.L[m]); groups.append(0)
    if _seed_glob(f"{D}/transfer_bma_ucb_seed*.pkl"):
        rows.append(_bma_row(D, U)); labels.append("BMA (argmax w)"); groups.append(0)
    for m in OURS_POOL:                   # ours: per-rule source over survivors
        tag = _ELIM_NAME.get(m, m)
        for rk in RULES:
            if _seed_glob(f"{D}/{m}_seed*.pkl"):
                rows.append(_ours_row(D, m, rk, U))
                labels.append(f"ours {tag} — {rk}"); groups.append(1)

    M = np.array(rows)
    fig, ax = plt.subplots(figsize=(0.62 * len(U) + 2.6, 0.46 * len(M) + 1.9))
    vmax = np.nanmax(M) if np.isfinite(M).any() else 1.0
    im = ax.imshow(M, cmap=CMAP, vmin=0, vmax=vmax, aspect="auto")

    # direct value labels on the meaningful cells (selective, per dataviz)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v) or v < 0.05:
                continue
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="#f4f4f2" if v > 0.55 * vmax else S.INK)

    ax.set_xticks(range(len(U)))
    ax.set_xticklabels([_short(u) for u in U], rotation=45, ha="right", color=S.INK_MUTED)
    ax.set_yticks(range(len(M)))
    ax.set_yticklabels(labels, color=S.INK)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # divider between the baseline block (top) and the ours block (bottom); the
    # row labels ("ours ...") already name the two groups, so no extra caption.
    if 0 in groups and 1 in groups:
        ax.axhline(groups.index(1) - 0.5, color=S.SPINE, lw=1.4)

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("fraction of BO iterations on this expert", color=S.INK_MUTED, fontsize=11)
    cbar.ax.tick_params(colors=S.INK_MUTED, length=0)
    cbar.outline.set_visible(False)
    ax.set_title(f"{tgt['title']}: which expert each method commits to",
                 fontsize=12.5, color=S.INK, loc="left", pad=10)
    fig.tight_layout()
    os.makedirs(OUTDIR, exist_ok=True)
    stem = f"{OUTDIR}/{tgt['stem']}_commit_heatmap"
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=190, bbox_inches="tight", facecolor=S.SURFACE)
    plt.close(fig)
    print(f"wrote {stem}.png / .pdf")


# ------------------------------------------------ FIG C: small-multiples row
def _surv_fraction(D, method, pool0):
    """(seeds x iters) array of FRACTION of the pool still alive, from a target's
    per-seed pkls (survivors = pool0 - cumulative kills). None if no runs."""
    rows = []
    for f in sorted(_seed_glob(f"{D}/{method}_seed*.pkl")):
        r = _load(f)
        H = _hlen(r)
        if H == 0:
            continue
        killed_at = collections.Counter(e["iter"] for e in r.elim_history)
        cnt, row = pool0, []
        for it in range(1, H + 1):
            cnt -= killed_at.get(it, 0)
            row.append(cnt)
        rows.append(row)
    if not rows:
        return None
    n = min(len(r) for r in rows)
    return np.array([r[:n] for r in rows], float) / pool0


def fig_multiples(tgts, method="transfer_ucb", stem="elim_pool_multiples"):
    """One row of small multiples: fraction of pool surviving (shared y) vs
    normalized BO progress (shared 0-1 x), mean + IQR band, one panel per task.
    Panels keep the caller's order (no re-sort); each annotated with the raw mean
    final count ('6.4 / 9'). The y-axis is clipped well below the lowest band to
    drop dead whitespace (all curves live in the top third of [0, 1])."""
    data = []
    for t in tgts:
        pool0 = t.get("pool0") or len(_expert_universe(t["dir"]))
        F = _surv_fraction(t["dir"], method, pool0)
        if F is not None:
            if t.get("cap"):                 # trim to a dimension-consistent horizon
                F = F[:, :t["n_init"] + t["cap"]]
            data.append((t, pool0, F))
    if not data:
        print("fig_multiples: no data"); return
    n = len(data)
    fig, axes = plt.subplots(1, n, figsize=(3.35 * n, 3.7), sharey=True)
    axes = np.atleast_1d(axes)
    c = ELIM_COLOR
    for ax, (t, pool0, F) in zip(axes, data):
        S.style_ax(ax)
        ax.tick_params(labelsize=20)                    # bigger tick numbers
        x = np.linspace(0, 1, F.shape[1])
        mean = F.mean(0)
        lo, hi = np.percentile(F, 25, 0), np.percentile(F, 75, 0)
        ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0, zorder=2)
        ax.plot(x, mean, color=c, lw=S.LW_SEC + 1.0, solid_capstyle="round", zorder=3)
        ax.axhline(1.0, color=S.SPINE, lw=1, ls=":", zorder=0)
        ax.set_xlim(0, 1); ax.set_ylim(0.5, 1.03)
        ax.set_yticks([.5, .75, 1.0])
        ax.set_xticks([0, .5, 1.0])
        ax.set_title(t["short"], fontsize=25, color=S.INK, pad=10)
        ax.set_xlabel("BO progress", color=S.INK_LABEL, fontsize=22)
        ax.annotate(f"{mean[-1] * pool0:.1f} / {pool0}", xy=(1, mean[-1]),
                    xytext=(-7, -14), textcoords="offset points", ha="right",
                    va="top", color=c, fontsize=22, fontweight="semibold")
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Fraction of pool", color=S.INK_LABEL, fontsize=22)
    fig.tight_layout()
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUTDIR}/{stem}.{ext}", dpi=190, bbox_inches="tight",
                    facecolor=S.SURFACE)
    plt.close(fig)
    print(f"wrote {OUTDIR}/{stem}.png / .pdf  ({n} panels, order: "
          f"{[t['short'] for t, _, _ in data]})")


# short panel titles for the small-multiples row (paper task names)
_SHORT = {"spike": "Spike", "reactor": "Reactor", "robot_t3": "Robot Push",
          "robot_t1": "Robot Push", "pushing_lv": "Robot Push",
          "spear_t1": "SPEAR", "spear_t5": "SPEAR"}

if __name__ == "__main__":
    S.apply_rc()
    for tgt in TARGETS:
        if not glob.glob(f"{tgt['dir']}/*.pkl"):
            print(f"skip {tgt['stem']}: no data in {tgt['dir']}")
            continue
        U = _expert_universe(tgt["dir"])
        pool0 = tgt.get("pool0") or len(U)
        print(f"[{tgt['key']}] pool of {pool0} experts: {[_short(u) for u in U]}")
        fig_pool(tgt, pool0)
        fig_commit(tgt, U)

    # pool-size ONLY, legacy transfer_ucb ONLY, for the other spear BO settings.
    for tgt in EXTRA_POOL_TARGETS:
        if not _seed_glob(f"{tgt['dir']}/transfer_ucb_seed*.pkl"):
            print(f"skip {tgt['stem']}: no transfer_ucb data in {tgt['dir']}")
            continue
        pool0 = tgt.get("pool0") or len(_expert_universe(tgt["dir"]))
        print(f"[{tgt['key']}] (legacy transfer_ucb only) pool0={pool0}")
        fig_pool(tgt, pool0, ours_pool=["transfer_ucb"])

    # small-multiples row: the 3 real-world tasks now (spike added when its K=8
    # run lands). One panel per task, fraction surviving, ordered by pruning.
    by_key = {t["key"]: t for t in TARGETS}
    row_keys = ["spike", "pushing_lv", "reactor", "spear_t1"]   # spike auto-joins when its K=8 run lands
    row = [dict(by_key[k], short=_SHORT[k]) for k in row_keys
           if k in by_key and glob.glob(f"{by_key[k]['dir']}/*.pkl")]
    if row:
        fig_multiples(row)
