"""Paired significance tests on FINAL CVaR regret for the three real-world panels.

Mirrors exactly the main-paper figure `fig:exp_realworld`:
  robot pushing  results/exp_pushing_lv_tr_bo/pushing_lv_bo        N_INIT=10, 60 iters
  reactor        results/exp_reactor_bo_fair/reactor_runaway_bo_b120  N_INIT=16, 40 iters
  SPEAR (t5)     results/exp_spear_cluster_bo/spear_cluster_bo300k3_tr_t5  N_INIT=40, 80 iters
same horizons / oracles / baseline sets as _plot_pushing_lv_bo.py,
_plot_reactor_bo_b120.py, _plot_spear_cluster.py.

OURS = transfer_ucb scored by the paper's default recommender (pessimistic /
Gamma-maximin); --rule switches to borda|medoid.

Test: seeds are matched across methods (shared initial design + GP conditioning),
so the natural test is a PAIRED one on the per-seed final regret. We report the
two-sided exact Wilcoxon signed-rank test, the one-sided version in the direction
"ours lower", the paired sign test (win/loss counts), and Holm-corrected p-values
within each benchmark. Effect sizes: median paired difference + a paired
bootstrap 95% CI, and the matched-pairs rank-biserial correlation.

Usage:
  python _sig_tests_realworld.py                 # pessimistic, seeds 0-9
  python _sig_tests_realworld.py --rule borda
  python _sig_tests_realworld.py --all-rules --csv out.csv
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
from itertools import product

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OURS = "transfer_ucb"
N_BOOT = 20000

# Baselines exactly as drawn in the main-paper panels, plus the from-scratch
# single-task family from Figure fig:exp_mle (RQ4) and the random-search floor.
TRANSFER_BASE = ["transfer_select_ucb", "transfer_select_ts", "transfer_select_kg",
                 "transfer_bma_ucb"]
NAIVE_BASE = ["rho_ucb_mle", "rho_ts_mle", "rho_kg", "random_search"]
# Baseline family the appendix table reports. "transfer" = only the baselines that
# receive the SAME source pool as ours (the RQ2/RQ3 comparison); "all" also adds the
# from-scratch single-task family and random search (RQ4). Set from --family.
FAMILY = "transfer"

LABEL = {
    "transfer_select_ucb": "CV-UCB (select)",
    "transfer_select_ts":  "CV-TS (select)",
    "transfer_select_kg":  "rho-KG^apx (select)",
    "transfer_bma_ucb":    "BMA-UCB",
    "rho_ucb_mle":         "CV-UCB (MLE, no transfer)",
    "rho_ts_mle":          "CV-TS (MLE, no transfer)",
    "rho_kg":              "rho-KG^apx (MLE, no transfer)",
    "random_search":       "random search",
}

PUSH_ORACLE_CACHE = "ccvar_bo/data/oracle_cache/pushing_lv_t0_alpha0.7.pkl"

BENCH = [
    dict(key="pushing", title="robot pushing", n_init=10, max_iters=60,
         dir="results/exp_pushing_lv_tr_bo/pushing_lv_bo", oracle="push"),
    dict(key="reactor", title="reactor", n_init=16, max_iters=40,
         dir="results/exp_reactor_bo_fair/reactor_runaway_bo_b120", oracle=1.523380),
    dict(key="spear_t5", title="SPEAR (t5)", n_init=40, max_iters=80,
         dir="results/exp_spear_cluster_bo/spear_cluster_bo300k3_tr_t5", oracle="empirical"),
    # Synthetic spike testbed (main-paper Figure fig:exp_spike). Runs live in ONE
    # merged pickle rather than per-seed files, and only the transfer family was
    # ever run on it, so it contributes no "no transfer" rows.
    dict(key="spike", title="spike (K=8)", n_init=8, max_iters=30,
         dir="results/spike_escape/spike_escape_K8.pkl", oracle=-0.55,
         merged=True),
]


# ----------------------------------------------------------------- loading ---
def _load(DIR, method, field, cap):
    """{seed: trajectory} for one method; seeds >= cap dropped."""
    out = {}
    for f in glob.glob(f"{DIR}/{method}_seed*.pkl"):
        s = int(os.path.basename(f)[:-4].rsplit("_seed", 1)[1])
        if cap is not None and s >= cap:
            continue
        r = pickle.load(open(f, "rb"))
        traj = getattr(r, field[0])[field[1]] if isinstance(field, tuple) else getattr(r, field)
        out[s] = np.asarray([float(v) for v in traj])
    return out


def _load_merged(PKL, method, rule, cap):
    """{seed: trajectory} from the merged spike pickle.

    ``rule`` is the recommender read-out for OURS and None for a baseline (whose
    trajectory is always its own incumbent). Records store the per-rule curves
    under 'by_rule'; only the OURS variants carry it, and we require it so that
    OURS is never silently scored by a different read-out than requested.
    """
    D = pickle.load(open(PKL, "rb"))
    out = {}
    for (m, s), rec in D["runs"].items():
        if m != method or (cap is not None and s >= cap):
            continue
        traj = rec["by_rule"][rule] if rule is not None else rec["inc_cvar"]
        out[s] = np.asarray([float(v) for v in traj])
    return out


def _oracle_for(b, cap):
    """Same oracle the corresponding plot script uses."""
    if isinstance(b["oracle"], float):
        return b["oracle"]
    if b["oracle"] == "push":
        return float(pickle.load(open(PUSH_ORACLE_CACHE, "rb"))["true_cvar_oracle"])
    # SPEAR: empirical best final true CVaR over every run in the directory
    # (_plot_spear_cluster._oracle_d), i.e. the min attainer has regret exactly 0.
    return min(float(pickle.load(open(f, "rb")).incumbent_true_cvar[-1])
               for f in glob.glob(f"{b['dir']}/*.pkl"))


def final_regrets(b, rule, cap, metric="final"):
    """{method: {seed: score}} at the panel's horizon.

    metric 'final' = regret of the last recommended design (the paper's headline
    number); 'auc' = mean regret over the BO phase, i.e. the anytime summary of
    the whole curve that the figures actually show.
    """
    DIR, oracle = b["dir"], _oracle_for(b, cap)
    T = b["n_init"] + b["max_iters"]          # index T-1 is the last plotted budget
    got = {}
    if b.get("merged"):
        ours = _load_merged(DIR, OURS, rule, cap)
    else:
        ours = _load(DIR, OURS, ("incumbent_cvar_by_rule", rule), cap)
    if not ours:
        raise SystemExit(f"no {OURS} results with rule={rule} in {DIR}")
    got["OURS"] = ours
    for m in TRANSFER_BASE + NAIVE_BASE:
        d = (_load_merged(DIR, m, None, cap) if b.get("merged")
             else _load(DIR, m, "incumbent_true_cvar", cap))
        if d:
            got[m] = d

    def score(v):
        t = min(T, len(v))
        return float(v[t - 1] - oracle) if metric == "final" \
            else float(np.mean(v[b["n_init"]:t] - oracle))

    return {m: {s: score(v) for s, v in d.items()} for m, d in got.items()}, oracle, T


# ------------------------------------------------------------------ stats ---
def paired_stats(ours, base):
    """ours/base: {seed: final regret}. Paired over the common seeds."""
    seeds = sorted(set(ours) & set(base))
    a = np.array([ours[s] for s in seeds])     # ours
    c = np.array([base[s] for s in seeds])     # baseline
    d = a - c                                  # <0 => ours better (lower regret)
    n = len(seeds)
    res = dict(n=n, seeds=seeds,
               ours_mean=a.mean(), ours_med=float(np.median(a)),
               base_mean=c.mean(), base_med=float(np.median(c)),
               med_diff=float(np.median(d)), mean_diff=float(d.mean()),
               wins=int((d < 0).sum()), losses=int((d > 0).sum()),
               ties=int((d == 0).sum()))
    nz = d[d != 0]
    if n < 2 or nz.size < 1:
        res.update(p_two=np.nan, p_one=np.nan, p_sign=np.nan, rbc=np.nan,
                   ci=(np.nan, np.nan))
        return res
    # Exact Wilcoxon signed-rank (n <= 25 -> exact null distribution), zeros pruned.
    mode = "exact" if nz.size <= 25 else "approx"
    res["p_two"] = float(stats.wilcoxon(a, c, zero_method="wilcox", method=mode).pvalue)
    res["p_one"] = float(stats.wilcoxon(a, c, zero_method="wilcox", method=mode,
                                        alternative="less").pvalue)
    # Matched-pairs rank-biserial correlation: +1 = ours lower on every pair.
    r = stats.rankdata(np.abs(nz))
    res["rbc"] = float((r[nz < 0].sum() - r[nz > 0].sum()) / r.sum())
    # Exact paired sign test (binomial on the non-tied pairs).
    res["p_sign"] = float(stats.binomtest(int((nz < 0).sum()), nz.size, 0.5).pvalue)
    # Paired bootstrap CI on the median paired difference.
    rng = np.random.default_rng(0)
    bs = np.median(d[rng.integers(0, n, size=(N_BOOT, n))], axis=1)
    res["ci"] = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    return res


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (NaNs passed through)."""
    idx = [i for i, p in enumerate(pvals) if np.isfinite(p)]
    adj = [np.nan] * len(pvals)
    order = sorted(idx, key=lambda i: pvals[i])
    m, run = len(order), 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def stars(p):
    if not np.isfinite(p):
        return "  - "
    return "***" if p < .001 else "** " if p < .01 else "*  " if p < .05 else "ns "


# ------------------------------------------------------- LaTeX results table ---
TEX = {                                   # paper-facing names (mathtext-free)
    "OURS":                r"\our",
    "transfer_select_ucb": "CV-UCB",
    "transfer_select_ts":  "CV-TS",
    "transfer_select_kg":  r"$\rho$KG$^{\mathrm{apx}}$",
    "transfer_bma_ucb":    "BMA-UCB",
    "rho_ucb_mle":         "CV-UCB",
    "rho_ts_mle":          "CV-TS",
    "rho_kg":              r"$\rho$KG$^{\mathrm{apx}}$",
    "random_search":       "random search",
}


def _fmt(v, scale):
    """3 significant-ish digits, consistent within a benchmark."""
    d = 0 if scale >= 100 else 1 if scale >= 10 else 2 if scale >= 1 else 3
    return f"{v:.{d}f}"


def _p(p):
    if not np.isfinite(p):
        return "--"
    return r"$<$0.001" if p < 0.001 else f"{p:.3f}"


def _and(items) -> str:
    """'a', 'a and b', 'a, b and c' -- for prose lists inside a caption."""
    items = list(items)
    if len(items) <= 1:
        return items[0] if items else ""
    return ", ".join(items[:-1]) + " and " + items[-1]


def latex_table(rule, cap, metric, out, use_holm=True):
    """Appendix table: per benchmark, per baseline -- mean+-SEM, median [IQR],
    win/loss/tie vs ours, and the exact paired Wilcoxon signed-rank p.

    ``use_holm`` adds the Holm-corrected p column (correction runs over the
    baselines within a benchmark); with ``use_holm=False`` only the RAW per-pair
    p is reported and the star marks raw p<0.05 -- note that with 8 comparisons
    per benchmark roughly one raw p<0.05 is expected under the global null, so an
    uncorrected table should be read for its W/L pattern, not cell by cell.

    The benchmark name is emitted as a spanning header row rather than a rotated
    \\multirow cell: the AAAI style file does not load multirow, and the appendix
    must not touch the preamble."""
    L = [r"% generated by _sig_tests_realworld.py --latex  (rule=" + rule
         + f", metric={metric}, seeds 0-{cap-1 if cap else 'all'}"
         + f", family={FAMILY}"
         + ("" if use_holm else ", RAW p, no multiplicity correction") + ")",
         # table* : the block is ~315pt wide, an AAAI column only 239pt.
         r"\begin{table*}[t]", r"\centering", r"\small",
         r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{lcccr" + ("r}" if use_holm else "}"), r"\toprule",
         r"Method & mean $\pm$ SEM & median [IQR] & W/L/T & $p$"
         + (r" & $p_{\text{Holm}}$ \\" if use_holm else r" \\")]

    n_ours: dict[int, list[str]] = {}      # seeds available -> benchmark titles
    n_short: list[str] = []                # "method (n) on benchmark" for the caption
    for b in BENCH:
        R = final_regrets(b, rule, cap, metric)[0]
        ours = R.pop("OURS")
        n_ours.setdefault(len(ours), []).append(b["title"])
        groups = [("transfer pool", [m for m in TRANSFER_BASE if m in R])]
        if FAMILY == "all":
            groups.append(("no transfer", [m for m in NAIVE_BASE if m in R]))
        methods = [m for g in groups for m in g[1]]
        st = {m: paired_stats(ours, R[m]) for m in methods}
        adj = holm([st[m]["p_two"] for m in methods])
        o = np.array(list(ours.values()))
        sc = max(abs(np.median(o)), 1e-9)

        # Bold the BEST (lowest) mean and median in the block -- which is not
        # always ours (e.g. CV-TS has the lower median on pushing).
        allv = {"OURS": o, **{m: np.array(list(R[m].values())) for m in methods}}
        bm = min(allv, key=lambda k: allv[k].mean())
        bq = min(allv, key=lambda k: np.median(allv[k]))

        def cell(k, v):
            mn = _fmt(v.mean(), sc) + r" $\pm$ " + _fmt(v.std(ddof=1) / np.sqrt(len(v)), sc)
            q1, q3 = np.percentile(v, [25, 75])
            md = f"{_fmt(np.median(v), sc)} [{_fmt(q1, sc)}, {_fmt(q3, sc)}]"
            return (rf"\textbf{{{mn}}}" if k == bm else mn), \
                   (rf"\textbf{{{md}}}" if k == bq else md)

        ncol = 6 if use_holm else 5          # total columns in the table
        mn, md = cell("OURS", o)
        L += [r"\midrule",
              rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{b['title']}}}}} \\",
              rf"\our & {mn} & {md} & --" + (" & -- & --" if use_holm else " & --") + r" \\"]
        k = 0
        for gname, ms in groups:
            if not ms:
                continue
            if len(groups) > 1:
                L.append(rf"\multicolumn{{{ncol}}}{{l}}{{\quad\emph{{vs.\ {gname}}}}} \\")
            for m in ms:
                s, a = st[m], adj[k]
                if s["n"] < len(ours):       # ran fewer seeds -> named in the caption
                    n_short.append(rf"{TEX[m]} on {b['title']} (${s['n']}$)")
                mn, md = cell(m, allv[m])
                # star follows whichever p the table actually reports
                pmark = a if use_holm else s["p_two"]
                star = r"$^{*}$" if np.isfinite(pmark) and pmark < .05 else ""
                tail = rf" & {_p(a)}{star} \\" if use_holm else rf"{star} \\"
                L.append(
                    rf"{TEX[m]} & {mn} & {md}"
                    rf" & {s['wins']}/{s['losses']}/{s['ties']}"
                    rf" & {_p(s['p_two'])}" + tail)
                k += 1

    name = "Final CVaR regret" if metric == "final" \
        else "Anytime (budget-averaged) CVaR regret"
    tail_txt = (r"$p_{\text{Holm}}$ its Holm correction over the baselines within a "
                r"benchmark; $^{*}$ marks $p_{\text{Holm}}<0.05$. "
                if use_holm else
                r"reported without a multiplicity correction, so $^{*}$ ($p<0.05$) marks "
                r"a single uncorrected pairwise test. ")
    # seed counts differ per benchmark (more seeds have landed on some), so the
    # caption states them explicitly instead of asserting a single n.
    seeds_txt = ("; ".join(f"${n}$ seeds on {_and(t)}"
                           for n, t in sorted(n_ours.items(), reverse=True))
                 if len(n_ours) > 1 else f"${next(iter(n_ours))}$ seeds")
    short_txt = (r"Methods that completed fewer seeds are compared on the seeds both "
                 r"methods ran: " + _and(sorted(set(n_short))) + ". "
                 if n_short else "")
    L += [r"\bottomrule", r"\end{tabular}",
          rf"\caption{{{name} of the recommended design on the synthetic spike testbed "
          rf"and the three real-world benchmarks, over {seeds_txt}; lower is better, "
          r"best per column in bold. W/L/T counts the seeds on which \our attains the "
          r"lower regret (seeds are matched across methods, so all comparisons are "
          r"paired). $p$ is the two-sided exact Wilcoxon signed-rank test against \our, "
          + tail_txt + short_txt +
          r"Regret is "
          r"measured against "
          r"a Monte-Carlo estimate of the optimum on robot pushing and against the best "
          r"value observed by any method on SPEAR, so individual runs can fall marginally "
          r"below zero.}",
          rf"\label{{tab:sig_{metric}}}", r"\end{table*}"]

    txt = "\n".join(L) + "\n"
    open(out, "w").write(txt)
    print(txt)
    print(f"wrote {out}")
    print(r"% NOTE: needs \usepackage{multirow,graphicx,booktabs}")


# ----------------------------------------------- all-vs-all win/loss matrix ---
SHORT = {"OURS": "OURS", "transfer_select_ucb": "CV-UCB", "transfer_select_ts": "CV-TS",
         "transfer_bma_ucb": "BMA-UCB", "transfer_select_kg": "rho-KG"}


def _wl(a, b):
    """Row-vs-column on the seeds both ran: (wins, losses, ties, n)."""
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in seeds])
    return int((d < 0).sum()), int((d > 0).sum()), int((d == 0).sum()), len(seeds)


def matrix_analysis(rule, cap, metric, methods=None):
    """Pairwise win/loss matrix among the TRANSFER methods only (the RQ1-RQ3
    panel: ours vs CV-UCB / CV-TS / BMA-UCB / rho-KG^apx). Cell (row, col) counts
    the seeds on which ROW attains the lower regret. Per benchmark, then pooled.
    """
    methods = methods or (["OURS"] + TRANSFER_BASE)
    per = {}
    for b in BENCH:
        R = final_regrets(b, rule, cap, metric)[0]
        per[b["key"]] = {m: R[m] for m in methods if m in R}

    name = "final regret" if metric == "final" else "anytime (AUC) regret"
    print(f"\n{'#'*104}\nPAIRWISE WIN/LOSS MATRIX -- transfer methods only, {name}, "
          f"rule={rule}\n    cell = (row wins / row losses) over the seeds both methods ran; "
          f"row wins = row has LOWER regret\n{'#'*104}")

    def show(title, tables):
        present = [m for m in methods if any(m in t for t in tables)]
        w = max(len(SHORT[m]) for m in present) + 2
        print(f"\n--- {title}")
        print(" " * (w + 2) + "".join(f"{SHORT[m]:>12}" for m in present) + f"{'TOTAL':>14}{'rank':>7}")
        ranks = {m: [] for m in present}
        for t in tables:                       # mean rank over all blocks
            ms = [m for m in present if m in t]
            for s in sorted(set.intersection(*[set(t[m]) for m in ms])):
                rk = stats.rankdata([t[m][s] for m in ms])
                for m, r in zip(ms, rk):
                    ranks[m].append(r)
        for i in present:
            cells, tw, tl = [], 0, 0
            for j in present:
                if i == j:
                    cells.append(f"{'--':>12}")
                    continue
                W = L = 0
                for t in tables:
                    if i in t and j in t:
                        w_, l_, _, _ = _wl(t[i], t[j])
                        W, L = W + w_, L + l_
                cells.append(f"{f'{W}/{L}':>12}")
                tw, tl = tw + W, tl + L
            mr = np.mean(ranks[i]) if ranks[i] else np.nan
            print(f"    {SHORT[i]:<{w}}" + "".join(cells) + f"{f'{tw}/{tl}':>14}{mr:>7.2f}")

    for b in BENCH:
        show(b["title"], [per[b["key"]]])
    show("POOLED over the 3 benchmarks", list(per.values()))

    # Ours vs each baseline, pooled, with the exact paired tests on the pooled pairs.
    print("\n--- OURS vs each baseline, POOLED over the 3 benchmarks (paired per seed)")
    print(f"    {'baseline':<12}{'n':>4}{'W':>4}{'L':>4}{'T':>4}"
          f"{'sign p':>9}{'Holm':>8}{'signrank p':>12}{'Holm':>8}")
    base = [m for m in methods if m != "OURS"]
    rec = {}
    for m in base:
        W = L = T = 0
        dif = []                          # per-benchmark z-scored paired diffs
        for t in per.values():
            if m not in t:
                continue
            w_, l_, t_, _ = _wl(t["OURS"], t[m])
            W, L, T = W + w_, L + l_, T + t_
            seeds = sorted(set(t["OURS"]) & set(t[m]))
            d = np.array([t["OURS"][s] - t[m][s] for s in seeds])
            sd = np.std(np.concatenate([[t["OURS"][s] for s in seeds],
                                        [t[m][s] for s in seeds]]))
            dif.append(d / sd if sd > 0 else d)      # scales differ per benchmark
        d = np.concatenate(dif)
        nz = d[d != 0]
        p_sign = float(stats.binomtest(W, W + L, 0.5).pvalue) if W + L else np.nan
        p_sr = float(stats.wilcoxon(d, zero_method="wilcox",
                                    method="exact" if nz.size <= 25 else "approx").pvalue) \
            if nz.size else np.nan
        rec[m] = (W, L, T, p_sign, p_sr)
    a_sign = holm([rec[m][3] for m in base])
    a_sr = holm([rec[m][4] for m in base])
    for m, s1, s2 in zip(base, a_sign, a_sr):
        W, L, T, p_sign, p_sr = rec[m]
        print(f"    {SHORT[m]:<12}{W+L+T:>4}{W:>4}{L:>4}{T:>4}"
              f"{p_sign:>9.4f}{s1:>7.4f}{stars(s1)}{p_sr:>12.4f}{s2:>7.4f}{stars(s2)}")
    print("    (signrank is on per-benchmark standardised paired differences, since the "
          "three\n     benchmarks live on different regret scales; sign test is scale-free)")


# --------------------------------- all-pairs significance (transfer only) ---
def pairwise_significance(rule, cap, metric):
    """EVERY method against EVERY other, transfer setups only (ours + the four
    transfer baselines). Paired Wilcoxon per unordered pair; Holm corrects over
    the 10 pairs within a benchmark. Then tallies, per method, how often it wins
    SIGNIFICANTLY -- so ours' hit-rate can be read against the baselines' own.
    """
    methods = ["OURS"] + TRANSFER_BASE
    name = "final regret" if metric == "final" else "anytime (AUC) regret"
    print(f"\n{'#'*100}\nALL-PAIRS SIGNIFICANCE -- transfer setups only, {name}, "
          f"rule={rule}\n{'#'*100}")

    tally = {m: dict(sw=0, sl=0, w=0, l=0, n=0) for m in methods}
    for b in BENCH:
        R = final_regrets(b, rule, cap, metric)[0]
        ms = [m for m in methods if m in R]
        pairs = [(i, j) for a, i in enumerate(ms) for j in ms[a + 1:]]
        st = {(i, j): paired_stats(R[i], R[j]) for i, j in pairs}
        adj = holm([st[p]["p_two"] for p in pairs])

        print(f"\n--- {b['title']}   ({len(pairs)} pairs, Holm over the {len(pairs)})")
        print(f"    {'comparison':<22}{'n':>3}{'W/L/T':>9}{'better':>10}"
              f"{'raw p':>9}{'Holm':>9}")
        for (i, j), a in zip(pairs, adj):
            s = st[(i, j)]
            better = SHORT[i] if s["med_diff"] < 0 else SHORT[j] if s["med_diff"] > 0 else "-"
            sig = np.isfinite(a) and a < .05
            wlt = f"{s['wins']}/{s['losses']}/{s['ties']}"
            print(f"    {SHORT[i] + ' vs ' + SHORT[j]:<22}{s['n']:>3}{wlt:>9}"
                  f"{better:>10}{s['p_two']:>9.4f}{a:>9.4f}{'  <== SIG' if sig else ''}")
            # tally (direction by the sign of the median paired difference)
            win, lose = (i, j) if s["med_diff"] < 0 else (j, i)
            for m in (i, j):
                tally[m]["n"] += 1
            if s["med_diff"] != 0:
                tally[win]["w"] += 1
                tally[lose]["l"] += 1
                if sig:
                    tally[win]["sw"] += 1
                    tally[lose]["sl"] += 1

    print(f"\n--- TALLY over all {sum(t['n'] for t in tally.values()) // 2} pairwise "
          f"comparisons (3 benchmarks x 10 pairs)")
    print(f"    {'method':<12}{'comparisons':>12}{'better in':>11}{'SIG wins':>10}"
          f"{'SIG losses':>12}")
    for m in sorted(methods, key=lambda k: -tally[k]["sw"]):
        t = tally[m]
        print(f"    {SHORT[m]:<12}{t['n']:>12}{t['w']:>11}{t['sw']:>10}{t['sl']:>12}")
    print("    ('better in' = lower median regret, no significance required; "
          "SIG = Holm-corrected p<0.05)")


# ------------------------------------- overall win/loss/tie across benchmarks ---
def overall_table(rule, cap, metric, out=None):
    """ONE summary row per method, pooled over the three real-world benchmarks.

    Every comparison is at the level of a (benchmark, seed) PAIR -- the seeds are
    matched across methods, so each pair is a legitimate head-to-head. Two views,
    both from the ROW method's perspective (a win = the row attains the LOWER
    regret):
      vs \\our        the row against \\our only          (<= 30 pairs: 3 x 10 seeds)
      round-robin    the row against every OTHER method  (<= 30 x 8 pairs)
    Methods that did not finish every seed contribute only the pairs they ran, so
    ``n`` is reported alongside; ``win rate`` is over the DECIDED pairs (ties
    excluded). ``mean rank`` ranks all methods within each (benchmark, seed) block
    (1 = lowest regret) over the blocks where every method is present.
    """
    per = [final_regrets(b, rule, cap, metric)[0] for b in BENCH]
    methods = ["OURS"] + [m for m in TRANSFER_BASE + NAIVE_BASE
                          if any(m in p for p in per)]

    def wlt(i, j):                       # row i vs col j, pooled over benchmarks
        W = L = T = 0
        for p in per:
            if i in p and j in p:
                w, l, t, _ = _wl(p[i], p[j])
                W, L, T = W + w, L + l, T + t
        return W, L, T

    vs_ours = {m: wlt(m, "OURS") for m in methods if m != "OURS"}
    rr = {m: tuple(sum(x) for x in zip(*[wlt(m, o) for o in methods if o != m]))
          for m in methods}

    # Mean rank: computed ONLY over the methods that completed every seed of every
    # benchmark, and then over ALL their blocks. Ranking over "whoever ran this
    # seed" would compare ranks drawn from different-sized fields, and intersecting
    # seeds across all methods would throw away the 6 reactor seeds that the
    # partially-run rho-KG (select) is missing. Partial methods get NaN -> "--".
    nseed = [max(len(d) for d in p.values()) for p in per]
    full = [m for m in methods
            if all(m in p and len(p[m]) == n for p, n in zip(per, nseed))]
    ranks = {m: [] for m in methods}
    for p, n in zip(per, nseed):
        for s in sorted(set.intersection(*[set(p[m]) for m in full])):
            rk = stats.rankdata([p[m][s] for m in full])
            for m, r in zip(full, rk):
                ranks[m].append(r)

    name = "final regret" if metric == "final" else "anytime (AUC) regret"
    print(f"\n{'#'*96}\nOVERALL WIN / LOSS / TIE across the 3 real-world benchmarks -- "
          f"{name}, rule={rule}\n    counts are (benchmark, seed) pairs; a WIN means the "
          f"row method has the LOWER regret\n{'#'*96}")
    print(f"\n    {'method':<30}{'vs OURS W/L/T':>16}{'round-robin W/L/T':>20}"
          f"{'win rate':>10}{'mean rank':>11}")
    for m in methods:
        v = "--" if m == "OURS" else "/".join(map(str, vs_ours[m]))
        W, L, T = rr[m]
        wr = W / (W + L) if W + L else float("nan")
        mr = f"{np.mean(ranks[m]):.2f}" if ranks[m] else "--"
        lab = r"OURS" if m == "OURS" else LABEL[m]
        print(f"    {lab:<30}{v:>16}{f'{W}/{L}/{T}':>20}{wr:>10.2f}{mr:>11}")
    print("    (round-robin pools each method against every OTHER method; win rate is "
          "over decided\n     pairs, ties excluded; mean rank is within a (benchmark, "
          "seed) block, 1 = best)")

    if not out:
        return
    rows = [r"% generated by _sig_tests_realworld.py --overall  (rule=" + rule
            + f", metric={metric}, seeds 0-{cap-1 if cap else 'all'})",
            r"\begin{table}[t]", r"\centering", r"\small",
            r"\begin{tabular}{lccc}", r"\toprule",
            r"Method & W/L/T vs \our & W/L/T overall & mean rank \\", r"\midrule"]
    # TEX[] reuses the same acquisition names in both families (CV-UCB is both a
    # transfer-pool and a no-transfer baseline), so the rows are grouped under a
    # family heading -- otherwise two rows read as duplicates.
    group_of = {m: "transfer pool" for m in TRANSFER_BASE}
    group_of.update({m: "no transfer (single-task)" for m in NAIVE_BASE})
    seen = None
    for m in methods:
        W, L, T = rr[m]
        mr = f"{np.mean(ranks[m]):.2f}" if ranks[m] else "--"
        lab = r"\our" if m == "OURS" else TEX[m]
        v = "--" if m == "OURS" else "/".join(map(str, vs_ours[m]))
        if m != "OURS" and group_of[m] != seen:
            seen = group_of[m]
            rows.append(rf"\multicolumn{{4}}{{l}}{{\emph{{{seen}}}}} \\")
        rows.append(rf"{lab} & {v} & {W}/{L}/{T} & {mr} \\")
        if m == "OURS":
            rows.append(r"\midrule")
    rows += [r"\bottomrule", r"\end{tabular}",
             rf"\caption{{Head-to-head record on {name} pooled over the three real-world "
             r"benchmarks (robot pushing, reactor, SPEAR), at the horizon of the "
             r"corresponding panel. Seeds are matched across methods, so each "
             r"(benchmark, seed) pair is a paired comparison; W/L/T counts the pairs on "
             r"which the row method attains the lower/higher/equal regret. "
             r"``vs \our'' uses \our as the sole opponent (at most $3\times10$ pairs); "
             r"``overall'' pools every opponent. Mean rank is computed within each "
             r"(benchmark, seed) block over the methods that completed every seed "
             r"(1 = lowest regret). "
             r"Methods that did not complete all seeds contribute only the pairs they "
             r"ran.}",
             rf"\label{{tab:overall_wlt_{metric}}}", r"\end{table}"]
    txt = "\n".join(rows) + "\n"
    open(out, "w").write(txt)
    print(f"\nwrote {out}")


# ------------------------------------------------- cross-benchmark ranks ---
def rank_analysis(rule, cap, metric):
    """Demsar-style aggregate: rank the methods within every (benchmark, seed)
    block, then Friedman over the blocks + Holm-corrected pairwise Wilcoxon of
    OURS against each baseline on the per-block ranks.

    CAVEAT: the classical protocol uses independent datasets as blocks; here only
    3 of the 30 blocks are independent problems (seeds within a benchmark share
    the problem), so this is a power-boosting summary, not an independent test.
    """
    # methods present with a complete seed set on every benchmark
    per = [final_regrets(b, rule, cap, metric)[0] for b in BENCH]
    common = set(per[0])
    for p in per:
        common &= {m for m, d in p.items() if len(d) >= max(len(x) for x in p.values())}
    methods = ["OURS"] + [m for m in TRANSFER_BASE + NAIVE_BASE if m in common]
    if len(methods) < 3:
        print("  (too few complete methods for a rank analysis)")
        return

    blocks = []                                   # one rank vector per (bench, seed)
    for p in per:
        for s in sorted(set.intersection(*[set(p[m]) for m in methods])):
            blocks.append(stats.rankdata([p[m][s] for m in methods]))   # 1 = lowest regret
    Rk = np.array(blocks)
    chi2, pf = stats.friedmanchisquare(*Rk.T)
    print(f"\n--- AGGREGATE over the 3 benchmarks ({Rk.shape[0]} (benchmark, seed) blocks, "
          f"{len(methods)} methods)")
    print(f"    Friedman chi2 = {chi2:.3f}, p = {pf:.4g}   (1 = best rank)")
    o = Rk[:, 0]
    ps = [float(stats.wilcoxon(o, Rk[:, j], zero_method="wilcox",
                               method="exact" if Rk.shape[0] <= 25 else "approx").pvalue)
          if np.any(o != Rk[:, j]) else np.nan for j in range(1, len(methods))]
    adj = holm(ps)
    print(f"    {'method':<30}{'mean rank':>10}   vs OURS: {'p':>8} {'Holm':>8}")
    print(f"    {'OURS (' + rule + ')':<30}{o.mean():>10.2f}")
    for j, m in enumerate(methods[1:]):
        print(f"    {LABEL[m]:<30}{Rk[:, j+1].mean():>10.2f}            "
              f"{ps[j]:>8.4f} {adj[j]:>7.4f}{stars(adj[j])}")


# ------------------------------------------------------------------ report ---
def run(rule, cap, rows, metric="final"):
    name = "FINAL CVaR regret at the panel's last budget" if metric == "final" \
        else "MEAN CVaR regret over the BO phase (anytime / AUC)"
    print(f"\n{'='*104}\nRECOMMENDER = {rule}   |   seeds 0-{cap-1 if cap else 'all'}"
          f"   |   metric = {name}\n{'='*104}")
    for b in BENCH:
        R, oracle, T = final_regrets(b, rule, cap, metric)
        ours = R.pop("OURS")
        methods = [m for m in TRANSFER_BASE + NAIVE_BASE if m in R]
        st = {m: paired_stats(ours, R[m]) for m in methods}
        adj_two = holm([st[m]["p_two"] for m in methods])
        adj_one = holm([st[m]["p_one"] for m in methods])

        o = np.array(sorted(ours.values()))
        print(f"\n--- {b['title']}  [{b['dir']}]")
        print(f"    horizon = n_init {b['n_init']} + {b['max_iters']} iters (budget index {T}), "
              f"oracle CVaR = {oracle:.6f}")
        print(f"    OURS ({OURS}, {rule}): n={len(o)}  mean={o.mean():.4f}  "
              f"median={np.median(o):.4f}  IQR=[{np.percentile(o,25):.4f}, {np.percentile(o,75):.4f}]")
        print(f"\n    {'baseline':<28}{'n':>3} {'base med':>10} {'ours med':>10} "
              f"{'Δmed(o-b)':>11} {'95% CI':>20} {'W/L/T':>8} "
              f"{'p 2-sided':>10} {'Holm':>8}    {'p 1-sid':>8} {'Holm':>8} {'rank-bis':>9}")
        for m, a2, a1 in zip(methods, adj_two, adj_one):
            s = st[m]
            lo, hi = s["ci"]
            print(f"    {LABEL[m]:<28}{s['n']:>3} {s['base_med']:>10.4f} {s['ours_med']:>10.4f} "
                  f"{s['med_diff']:>+11.4f} [{lo:>+8.4f},{hi:>+8.4f}] "
                  f"{s['wins']}/{s['losses']}/{s['ties']:<4} "
                  f"{s['p_two']:>10.4f} {a2:>7.4f}{stars(a2)} {s['p_one']:>8.4f} {a1:>7.4f} "
                  f"{s['rbc']:>+9.2f}")
            rows.append(dict(rule=rule, metric=metric, benchmark=b["key"], baseline=m, n=s["n"],
                             ours_mean=s["ours_mean"], ours_median=s["ours_med"],
                             base_mean=s["base_mean"], base_median=s["base_med"],
                             median_diff=s["med_diff"], ci_lo=lo, ci_hi=hi,
                             wins=s["wins"], losses=s["losses"], ties=s["ties"],
                             p_wilcoxon_two=s["p_two"], p_wilcoxon_two_holm=a2,
                             p_wilcoxon_one=s["p_one"], p_wilcoxon_one_holm=a1,
                             p_sign=s["p_sign"], rank_biserial=s["rbc"]))
        print("    (Δmed < 0 and rank-biserial > 0 mean OURS has the LOWER regret; "
              "Holm is over the baselines within this panel)")
    rank_analysis(rule, cap, metric)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="pessimistic", choices=["pessimistic", "borda", "medoid"])
    ap.add_argument("--all-rules", action="store_true")
    ap.add_argument("--cap", type=int, default=10, help="use seeds 0..cap-1 (0 = all)")
    ap.add_argument("--metric", default="final", choices=["final", "auc", "both"])
    ap.add_argument("--matrix", action="store_true",
                    help="only the all-vs-all win/loss matrix over the transfer methods")
    ap.add_argument("--overall", default=None, nargs="?", const="-", metavar="OUT.tex",
                    help="overall W/L/T table pooled over the 3 benchmarks (optionally "
                         "written to OUT.tex)")
    ap.add_argument("--pairwise", action="store_true",
                    help="all-pairs significance among the transfer setups only")
    ap.add_argument("--latex", default=None, metavar="OUT.tex",
                    help="write the appendix Wilcoxon table to OUT.tex")
    ap.add_argument("--no-holm", action="store_true",
                    help="LaTeX table: report RAW per-pair p only (no Holm column)")
    ap.add_argument("--family", default="transfer", choices=["transfer", "all"],
                    help="'transfer' = only baselines sharing the source pool; "
                         "'all' = also the single-task family and random search")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    FAMILY = args.family
    os.chdir(HERE)
    np.set_printoptions(suppress=True)
    rows: list[dict] = []
    metrics = ["final", "auc"] if args.metric == "both" else [args.metric]
    for rule, metric in product(
            ["pessimistic", "borda", "medoid"] if args.all_rules else [args.rule], metrics):
        if args.overall:
            overall_table(rule, args.cap or None, metric,
                          None if args.overall == "-" else args.overall)
        elif args.pairwise:
            pairwise_significance(rule, args.cap or None, metric)
        elif args.latex:
            latex_table(rule, args.cap or None, metric, args.latex,
                        use_holm=not args.no_holm)
        elif args.matrix:
            matrix_analysis(rule, args.cap or None, metric)
        else:
            run(rule, args.cap or None, rows, metric)

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")
