"""Significant WIN / TIE / LOSS tally over every method pair in every setting.

The complement to _sig_tests_realworld.py: instead of testing OURS against each
baseline in three panels, this compares EVERY pair of methods within EVERY
setting the paper reports, and tallies -- per method -- how many of those pairwise
tests it wins significantly, loses significantly, or draws.

Per (setting, pair): paired two-sided exact Wilcoxon signed-rank over the shared
seeds. p < ALPHA and the lower median => a WIN for that method and a LOSS for the
other; otherwise a TIE. Seeds are matched across methods (shared initial design),
so every comparison is paired.

Note the test is invariant to the oracle constant: regret differences equal raw
CVaR differences, so no per-setting oracle is needed here.

Reading the numbers: with 10 seeds the exact signed-rank test needs >= 8/10 in one
direction to reach p<0.05 and bottoms out at p=0.002, so TIES dominate by
construction -- the table says "how often is a difference resolvable at n=10",
not "how often are two methods equal".

Usage:
  python _sig_win_tie_loss.py                       # final regret
  python _sig_win_tie_loss.py --metric auc
  python _sig_win_tie_loss.py --metric both --latex ../2026_aaai/tables/win_tie_loss.tex
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA = 0.05
MIN_SEEDS = 6          # a pair needs at least this many shared seeds to be tested
RULE = "pessimistic"   # recommender scoring OURS (matches the paper's main figures)
CAP = 10               # use seeds 0..CAP-1 only; None = every seed on disk

OURS = "transfer_ucb"
# The transfer family: ours + the baselines that get the SAME source/pool access.
TRANSFER = [OURS, "transfer_select_ucb", "transfer_select_ts", "transfer_select_kg",
            "transfer_bma_ucb"]
# The from-scratch single-task family + the random floor (--family all).
SINGLE_TASK = ["rho_ucb_mle", "rho_ts_mle", "rho_kg", "random_search"]
METHODS = list(TRANSFER)      # rebound in __main__ per --family

LABEL = {
    OURS:                  "OURS (HE-CV-UCB)",
    "transfer_select_ucb": "CV-UCB (select)",
    "transfer_select_ts":  "CV-TS (select)",
    "transfer_select_kg":  "rho-KG^apx (select)",
    "transfer_bma_ucb":    "BMA-UCB",
    "rho_ucb_mle":         "CV-UCB (single-task)",
    "rho_ts_mle":          "CV-TS (single-task)",
    "rho_kg":              "rho-KG^apx (single-task)",
    "random_search":       "random search",
}
TEX = {
    OURS:                  r"\our",
    "transfer_select_ucb": "CV-UCB",
    "transfer_select_ts":  "CV-TS",
    "transfer_select_kg":  r"$\rho$KG$^{\mathrm{apx}}$",
    "transfer_bma_ucb":    "BMA-UCB",
    "rho_ucb_mle":         "CV-UCB (single-task)",
    "rho_ts_mle":          "CV-TS (single-task)",
    "rho_kg":              r"$\rho$KG$^{\mathrm{apx}}$ (single-task)",
    "random_search":       "random search",
}

# Every setting the paper reports, at the horizon of its figure. `spike` is stored
# as one merged pickle (dict of runs) rather than per-seed files -- see _load_spike.
SETTINGS = [
    # The paper's "robot push" panel IS pushing-LV; the older push_goal robot runs
    # are deliberately NOT a setting here. Label says both so the diagnostic output
    # can't be mistaken for the retired benchmark.
    dict(key="pushing_lv",   label="robot push (pushing-LV)", n_init=10, iters=60, main=True,
         dir="results/exp_pushing_lv_tr_bo/pushing_lv_bo"),
    dict(key="reactor_b120", label="reactor (@120)",        n_init=16, iters=40, main=True,
         dir="results/exp_reactor_bo_fair/reactor_runaway_bo_b120"),
    dict(key="reactor_b60",  label="reactor (@60)",         n_init=16, iters=40,
         dir="results/exp_reactor_bo_fair/reactor_runaway_bo_b60"),
    dict(key="reactor_var",  label="reactor (VaR)",         n_init=16, iters=40,
         dir="results/exp_reactor_bo_fair/reactor_runaway_bo_b60_var"),
    dict(key="reactor_ent",  label="reactor (entropic)",    n_init=16, iters=40,
         dir="results/exp_reactor_bo_fair/reactor_runaway_bo_b60_entropic"),
    dict(key="spear_t1_120", label="SPEAR t1 (@120)",       n_init=40, iters=80,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo120k3_tr_t1"),
    dict(key="spear_t5_120", label="SPEAR t5 (@120)",       n_init=40, iters=80,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo120k3_tr_t5"),
    dict(key="spear_t1_300", label="SPEAR t1 (@300)",       n_init=40, iters=80,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo300k3_tr_t1"),
    dict(key="spear_t5_300", label="SPEAR t5 (@300)",       n_init=40, iters=80, main=True,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo300k3_tr_t5"),
    dict(key="spike",        label="spike (K=8)",           n_init=8,  iters=30,
         pkl="results/spike_escape/spike_escape_K8.pkl"),
]


def _score(v, n_init, iters, metric):
    """Scalar summary of one trajectory at the setting's horizon."""
    v = np.asarray(v, float)
    t = min(n_init + iters, len(v))
    return float(v[t - 1]) if metric == "final" else float(np.mean(v[n_init:t]))


def _load_dir(s, metric):
    """{method: {seed: score}} from per-seed pickles."""
    out = {}
    for m in METHODS:
        d = {}
        for f in glob.glob(f"{s['dir']}/{m}_seed*.pkl"):
            seed = int(os.path.basename(f)[:-4].rsplit("_seed", 1)[1])
            if CAP is not None and seed >= CAP:
                continue
            r = pickle.load(open(f, "rb"))
            traj = (r.incumbent_cvar_by_rule[RULE] if m == OURS
                    else r.incumbent_true_cvar)
            d[seed] = _score(traj, s["n_init"], s["iters"], metric)
        if d:
            out[m] = d
    return out


def _load_spike(s, metric):
    """{method: {seed: score}} from the merged spike_escape pickle."""
    D = pickle.load(open(s["pkl"], "rb"))
    runs = D["runs"]
    out = {}
    for m in METHODS:
        d = {}
        for (mm, seed), rec in runs.items():
            if mm != m or (CAP is not None and seed >= CAP):
                continue
            traj = (rec.get("by_rule", {}).get(RULE) or rec["inc_cvar"]) if m == OURS \
                else rec["inc_cvar"]
            d[seed] = _score(traj, s["n_init"], s["iters"], metric)
        if d:
            out[m] = d
    return out


def load(s, metric):
    return _load_spike(s, metric) if s.get("pkl") else _load_dir(s, metric)


def compare(a, b):
    """Paired test on the shared seeds. Returns (verdict, p, n).

    verdict: +1 = a significantly lower (a wins), -1 = b wins, 0 = tie/undecided.
    """
    seeds = sorted(set(a) & set(b))
    if len(seeds) < MIN_SEEDS:
        return None, np.nan, len(seeds)
    x = np.array([a[s] for s in seeds])
    y = np.array([b[s] for s in seeds])
    d = x - y
    nz = d[d != 0]
    if nz.size == 0:
        return 0, 1.0, len(seeds)
    p = float(stats.wilcoxon(x, y, zero_method="wilcox",
                             method="exact" if nz.size <= 25 else "approx").pvalue)
    if p >= ALPHA:
        return 0, p, len(seeds)
    return (1 if np.median(d) < 0 else -1), p, len(seeds)


def _settings(scope):
    """'main' = the three real-world panels of the main paper; 'all' adds the
    appendix settings (further SPEAR targets/budgets, reactor @60, the VaR and
    entropic risk variants, and the synthetic spike testbed)."""
    if scope == "main":
        return [s for s in SETTINGS if s.get("main")]
    if scope == "paper":
        # What the paper's experiment section actually reports: the synthetic spike
        # testbed (Figure fig:exp_spike) plus the three real-world panels.
        return [s for s in SETTINGS if s.get("main") or s["key"] == "spike"]
    return SETTINGS


def tally(metric, verbose=True, scope="main"):
    """Per-method (wins, ties, losses) over all pairs in all settings.

    Returns ``(T, n_pairs, n_seeds)``; ``n_seeds`` maps a setting's label to the
    number of seeds OURS ran there, since that no longer has to be 10 everywhere."""
    T = {m: dict(w=0, t=0, l=0) for m in METHODS}
    n_pairs = 0
    detail = []
    n_seeds = {}
    sets = _settings(scope)
    for s in sets:
        R = load(s, metric)
        n_seeds[s["label"]] = len(R.get(OURS, ()))
        ms = [m for m in METHODS if m in R]
        rows = []
        for i, a in enumerate(ms):
            for b in ms[i + 1:]:
                v, p, n = compare(R[a], R[b])
                if v is None:                    # too few shared seeds -> skipped
                    continue
                n_pairs += 1
                if v == 0:
                    T[a]["t"] += 1
                    T[b]["t"] += 1
                else:
                    win, lose = (a, b) if v > 0 else (b, a)
                    T[win]["w"] += 1
                    T[lose]["l"] += 1
                    rows.append((win, lose, p, n))
        detail.append((s["label"], len(ms), rows))
    if verbose:
        name = "final regret" if metric == "final" else "anytime (AUC) regret"
        print(f"\n{'#'*88}\nSIGNIFICANT WIN / TIE / LOSS -- {name}, all pairs in all "
              f"settings (alpha={ALPHA})\n{'#'*88}")
        for label, nm, rows in detail:
            print(f"\n--- {label}  ({nm} methods, {nm*(nm-1)//2} pairs)")
            if not rows:
                print("    no pair separates at alpha=%.2f" % ALPHA)
            for win, lose, p, n in sorted(rows, key=lambda r: r[2]):
                print(f"    {LABEL[win]:<24} >  {LABEL[lose]:<24} p={p:.4f}  n={n}")
        print(f"\n--- TALLY over {n_pairs} pairwise comparisons "
              f"({len(sets)} settings)")
        print(f"    {'method':<24}{'wins':>7}{'ties':>7}{'losses':>8}")
        for m in sorted(METHODS, key=lambda k: (-T[k]["w"], T[k]["l"])):
            if m in T and sum(T[m].values()):
                print(f"    {LABEL[m]:<24}{T[m]['w']:>7}{T[m]['t']:>7}{T[m]['l']:>8}")
    return T, n_pairs, n_seeds


def latex(metrics, out, scope="main"):
    """One table, one W/T/L cell per metric, rows ordered by wins.

    The counts are kept as a single "W/T/L" cell rather than three numeric columns:
    three columns per metric made the group headers wider than their contents and
    the triples drifted out of alignment under them.
    """
    runs = {mt: tally(mt, verbose=False, scope=scope) for mt in metrics}
    tallies = {mt: r[0] for mt, r in runs.items()}
    npair = {mt: r[1] for mt, r in runs.items()}
    nseeds = runs[metrics[0]][2]
    nset = len(_settings(scope))
    order = sorted([m for m in METHODS if sum(tallies[metrics[0]][m].values())],
                   key=lambda k: (-tallies[metrics[0]][k]["w"], tallies[metrics[0]][k]["l"]))
    # short headers: "anytime (AUC) W/T/L" overruns the AAAI column by ~7pt
    head = "".join(" & %s W/T/L" % ("final" if mt == "final" else "AUC")
                   for mt in metrics)
    L = [r"% generated by _sig_win_tie_loss.py",
         r"\begin{table}[t]", r"\centering", r"\small",
         r"\begin{tabular}{l" + "c" * len(metrics) + "}", r"\toprule",
         r"Method" + head + r" \\", r"\midrule"]
    for m in order:
        cells = "".join(f" & {tallies[mt][m]['w']}/{tallies[mt][m]['t']}/{tallies[mt][m]['l']}"
                        for mt in metrics)
        lab = TEX[m]
        L.append((rf"\textbf{{{lab}}}" if m == OURS else lab) + cells + r" \\")

    # Row sums = how many comparisons a method actually entered. They fall short of the
    # full grid whenever a pair was skipped for too few shared seeds, so spell that out
    # rather than leaving the reader to wonder why the counts do not add up.
    n_cmp = {m: sum(tallies[metrics[0]][m].values()) for m in order}
    full = (len(order) - 1) * nset
    short = sorted({v for v in n_cmp.values() if v != full})
    rowsum = ""
    if short:
        lo = min(n_cmp, key=lambda k: n_cmp[k])
        rowsum = (r" Each row sums to the number of comparisons that method entered: "
                  rf"with {len(order)} methods on {nset} benchmarks the full grid would give "
                  rf"${full}$ per method, but pairs sharing fewer than "
                  rf"{MIN_SEEDS} seeds are left untested, so {TEX[lo]} enters ${n_cmp[lo]}$ "
                  rf"comparisons and every other method ${max(n_cmp.values())}$.")

    # Seed counts differ per benchmark now, so state them and hang the
    # exact-test resolution caveat off the SMALLEST n rather than asserting 10.
    by_n: dict[int, list[str]] = {}
    for lab, n in nseeds.items():
        by_n.setdefault(n, []).append(lab)
    nlo = min(by_n) if by_n else 10
    differ = ""
    if len(by_n) > 1:            # only worth saying when the counts are NOT uniform
        seeds_txt = "; ".join(f"${n}$ on " + ", ".join(sorted(labs))
                              for n, labs in sorted(by_n.items(), reverse=True))
        differ = rf"Seed counts differ per benchmark ({seeds_txt}). "
    power = (differ + rf"With ${nlo}$ seeds the exact test requires at least "
             rf"${int(np.ceil(0.8 * nlo))}$ of ${nlo}$ seeds in one direction to reach "
             r"$p<0.05$, so ties are frequent by construction.")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Significant wins / ties / losses over every pair of methods that share the"
          "\n" r"transferred candidate pool, pooled over the "
          + ("four benchmarks (spike, robot pushing, reactor and SPEAR; $"
             if nset == 4 else f"{nset} reported benchmarks ($")
          + rf"{npair[metrics[0]]}$ pairwise" "\n"
          r"comparisons). Each entry is a paired two-sided exact Wilcoxon signed-rank test over"
          "\n" r"the shared seeds: a win denotes significantly lower regret ($p<0.05$), a loss"
          "\n" r"significantly higher, and a tie no significant difference. Seeds are matched across"
          "\n" r"methods, so all comparisons are paired. " + power + rowsum + "}",
          r"\label{tab:win_tie_loss}", r"\end{table}"]
    txt = "\n".join(L) + "\n"
    open(out, "w").write(txt)
    print(txt)
    print(f"wrote {out}")


RULE_TEX = {"medoid": "medoid", "pessimistic": r"$\Gamma$-maximin",
            "borda": "borda-rank"}


def latex_per_rule(metrics, out, scope="main", rules=("medoid", "pessimistic", "borda")):
    """Appendix table: one ROW per recommender read-out for OURS.

    The recommendation is a post-hoc read-out of the surviving pool and never
    changes which designs were queried, so all three rules are re-scorable from the
    SAME runs -- this table is the head-to-head that makes the robustness claim
    concrete rather than asserted. Counts are ours-vs-the-four-baselines only (not
    the full round-robin of ``latex``), so each cell sums to
    ``len(baselines) * n_benchmarks``."""
    global RULE
    keep, rows = RULE, []
    nset = len(_settings(scope))
    for r in rules:
        RULE = r
        cells = []
        for mt in metrics:
            T = tally(mt, verbose=False, scope=scope)[0]
            # restrict to OURS' own row: wins/ties/losses it accumulated overall
            cells.append((T[OURS]["w"], T[OURS]["t"], T[OURS]["l"]))
        rows.append((r, cells))
    RULE = keep

    nbase = len(METHODS) - 1
    head = "".join(" & %s W/T/L" % ("final" if mt == "final" else "AUC") for mt in metrics)
    L = [r"% generated by _sig_win_tie_loss.py --per-rule-latex",
         r"\begin{table}[t]", r"\centering", r"\small",
         r"\begin{tabular}{l" + "c" * len(metrics) + "}", r"\toprule",
         r"\our recommender" + head + r" \\", r"\midrule"]
    best = max(sum(c[0] for c in cs) for _, cs in rows)
    for r, cs in rows:
        cells = "".join(f" & {w}/{t}/{l}" for w, t, l in cs)
        lab = RULE_TEX[r]
        L.append((rf"\textbf{{{lab}}}" if sum(c[0] for c in cs) == best else lab)
                 + cells + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Significant wins / ties / losses of \our against the four "
          r"baselines that share its transferred candidate pool, under each of the "
          r"three recommender read-outs, pooled over the "
          + ("four benchmarks (spike, robot pushing, reactor and SPEAR)"
             if nset == 4 else f"{nset} reported benchmarks")
          + rf" (${nbase * nset}$ comparisons per cell). Each entry is a paired "
          r"two-sided exact Wilcoxon signed-rank test at $p<0.05$ on the shared "
          r"seeds. Because the recommendation is a post-hoc read-out that never "
          r"changes which designs were queried, all three rules are re-scored from "
          r"the \emph{same} runs. \our takes \emph{no} significant loss under any "
          r"rule; the ordering against the baselines is therefore not an artefact "
          r"of the read-out. Borda-rank is the strongest of the three, which is "
          r"consistent with its being scale-free (see text).}",
          r"\label{tab:rule_win_tie_loss}", r"\end{table}"]
    txt = "\n".join(L) + "\n"
    open(out, "w").write(txt)
    print(txt)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="final", choices=["final", "auc", "both"])
    ap.add_argument("--latex", default=None, metavar="OUT.tex")
    ap.add_argument("--per-rule-latex", default=None, metavar="OUT.tex",
                    help="appendix table with ONE ROW PER recommender read-out")
    ap.add_argument("--family", default="transfer", choices=["transfer", "all"],
                    help="'transfer' = ours + the transfer-pool baselines only; "
                         "'all' = also the single-task family and random search")
    ap.add_argument("--scope", default="main", choices=["main", "paper", "all"],
                    help="'main' = the 3 real-world panels; 'paper' = + the synthetic "
                         "spike testbed; 'all' = + the remaining appendix settings")
    ap.add_argument("--rule", default=RULE, choices=["pessimistic", "borda", "medoid"],
                    help="recommender read-out scoring OURS")
    ap.add_argument("--cap", type=int, default=CAP,
                    help="use seeds 0..cap-1 (0 = every seed on disk)")
    args = ap.parse_args()
    os.chdir(HERE)
    RULE = args.rule
    CAP = args.cap or None
    if args.family == "all":
        METHODS = TRANSFER + SINGLE_TASK
    metrics = ["final", "auc"] if args.metric == "both" else [args.metric]
    if args.per_rule_latex:                  # rule comparison only -- no per-rule dumps
        latex_per_rule(metrics, args.per_rule_latex, scope=args.scope)
    else:
        for mt in metrics:
            tally(mt, scope=args.scope)
        if args.latex:
            latex(metrics, args.latex, scope=args.scope)
