"""Shared plotting style for the paper figures (reactor / spear / spike).

Single source of truth so every ``figures_paper/*`` figure is visually
identical: canonical colours (identity follows the ENTITY, never its rank),
method labels, axis/spine styling, the mean+-s.e. band helper, and log-axis
tick formatting. Import from here; do not redefine colours/labels locally.

Ours is a SINGLE line now -- HE-CV-UCB (bright azure), drawn at hero weight;
tail elim has been dropped from the paper figures. Baselines are black + greys,
SOLID and thin, kept individually identifiable by a distinct MARKER each
(o/s/^/D) rather than by hue. Typeface = Fira Sans (labels SemiBold, numbers Thin).
"""
from __future__ import annotations

import math
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker, font_manager as _fm
from matplotlib.lines import Line2D

# --- surfaces / ink ----------------------------------------------------------
SURFACE = "#fcfcfb"     # chart surface (very light warm gray)
GRID = "#e3e3df"        # recessive y-grid
SPINE = "#c9c9c4"       # dotted reference lines (axhline/axvline) -- stay recessive
AXIS = "#000000"        # x/y axis spines + tick marks -- black for a crisp frame
INK = "#2a2a27"         # primary text (legend, titles)
INK_MUTED = "#52514e"   # tick numbers (kept muted, a step lighter than labels)
INK_LABEL = "#383734"   # x/y axis LABELS -- darker gray than ticks for readability
FLOOR = 1e-3            # log-plot lower clamp for regret bands

# Paper geometry: a COMPACT canvas with OVERSIZED lines + text, so the result
# stays legible when dropped into a single paper column. All figures share this.
FIGSIZE = (5.6, 3.9)

# --- canonical palette -------------------------------------------------------
# Ours = ONE bright-azure line (HE-CV-UCB), at hero weight. Baselines are black +
# greys, kept apart by a DISTINCT MARKER each (see MARKER) rather than by hue or
# dashes -- so the panel stays monochrome-calm but the four lines are still
# individually identifiable.
HERO = "#009E73"   # ours: HE-CV-UCB (RU) -- joint-Gram tightened elim (green)
SEC = "#1B7FD4"    # ours: HE-CV-UCB -- brighter azure, the primary hero line

C = {
    "transfer_ucb_tail":   HERO,        # (retired) tail elim -- no longer plotted
    "transfer_ucb":        SEC,         # ours: HE-CV-UCB (azure hero)
    "transfer_ucb_ru_elim": HERO,       # ours: HE-CV-UCB (RU) -- tightened elim (green)
    "transfer_ucb_union":  "#56B4E9",   # ours: union elim (sky blue, ours family)
    "transfer_ucb_noelim": "#808080",   # ours: no-elim control (neutral)
    "transfer_select_ucb": "#000000",   # CV-UCB  (black,     marker o)
    "transfer_select_ts":  "#595959",   # CV-TS   (dark grey, marker s)
    "transfer_select_kg":  "#909090",   # CV-KG   (mid grey,  marker ^)
    "transfer_bma_ucb":    "#bfbfbf",   # BMA-UCB (light grey,marker D)
    "random_search":       "#B3B3B3",   # random  (light grey, off to the side)
}

# per-baseline marker -- the lever that makes four monochrome lines identifiable.
# ours carries no marker (its colour + weight already single it out).
MARKER = {
    "transfer_select_ucb": "o",
    "transfer_select_ts":  "s",
    "transfer_select_kg":  "^",
    "transfer_bma_ucb":    "D",
    "random_search":       "v",
}

L = {
    "transfer_ucb_tail":   "ours — tail elim",
    "transfer_ucb":        "HE-CV-UCB",
    "transfer_ucb_ru_elim": "HE-CV-UCB (RU)",
    "transfer_ucb_union":  "ours — union elim",
    "transfer_ucb_noelim": "ours — no elim (control)",
    "transfer_select_ucb": "CV-UCB",
    "transfer_select_ts":  "CV-TS",
    # KG baselines run the APPROXIMATE rho-KG (Cakmak) -- name them for what they
    # are (mathtext; apply_rc maps the mathtext fonts onto the house family).
    "transfer_select_kg":  r"$\rho\mathregular{KG}^{\mathregular{apx}}$",
    "transfer_bma_ucb":    "BMA-UCB",
    "random_search":       "Random Search",
}

# the ours lines shown in the headline figures (transfer framework + borda
# recommender): HE-CV-UCB (azure) and its RU-tightened-elim variant (green).
# tail elim was dropped from the paper. Scripts skip any that lack data on disk.
OURS_HEADLINE = ["transfer_ucb"]

# Baselines are SOLID now (no dashes): they are separated from ours by being
# grayscale + thin, and told apart from each other by tone + the legend. The
# DASH map is kept (all solid) so call sites that pass ``ls=S.DASH[m]`` still work.
_BASE_DASH = "-"
DASH = {
    "transfer_select_ucb": _BASE_DASH,
    "transfer_select_ts":  _BASE_DASH,
    "transfer_select_kg":  _BASE_DASH,
    "transfer_bma_ucb":    _BASE_DASH,
    "random_search":       _BASE_DASH,
}

# uncertainty-band opacities: ours prominent, baselines faint. Legacy (SEC) is
# now the sole ours line, so it inherits the HERO band opacity.
A_HERO, A_BASE = 0.16, 0.06
A_SEC = A_HERO

# reference lines (spike figure): neutral target + warm trap.
REF = {"optimal": INK_MUTED, "trap": "#D55E00"}

# line weights: ours prominent, baselines thin. Legacy (SEC) is the sole ours
# line now, so it renders at HERO weight; baselines are thinner than before.
LW_HERO, LW_BASE = 3.2, 1.5
LW_SEC = LW_HERO

# --- trajectory smoothing ----------------------------------------------------
# The recommender-based regret curves (incumbent_cvar_by_rule) are NOT best-so-far
# monotone -- the recommendation can jump between pool members iteration to iteration
# -- so the raw traces are visually wiggly. SMOOTH_W is the width of a centred
# moving average applied per-seed (over F(x,w)-evaluation index) INSIDE band()
# before the mean/median + band are formed; 1 = off (raw), 3 = the paper-smoothed
# variant. Set it around the plotting calls (e.g. ``for S.SMOOTH_W in (1, 3):``)
# and append ``smooth_tag()`` to the output filename to keep both variants.
SMOOTH_W = 1


def _smooth(Y, w):
    """Centred moving average of width ``w`` along the last axis (per seed row).

    Length-preserving: the endpoints average the partial window that fits, so the
    curve is not shortened and the x-axis (# evaluations) stays aligned. ``w<=1``
    returns ``Y`` unchanged."""
    if w is None or w <= 1:
        return Y
    A = np.asarray(Y, float)
    flat = A.ndim == 1
    if flat:
        A = A[None, :]
    k, n = w // 2, A.shape[1]
    out = np.empty_like(A)
    for i in range(n):
        out[:, i] = A[:, max(0, i - k):min(n, i + k + 1)].mean(axis=1)
    return out[0] if flat else out


def smooth_tag() -> str:
    """Filename suffix for the current smoothing setting ('' when off)."""
    return "" if SMOOTH_W <= 1 else "_smooth"


# --- typeface: Fira Sans (labels SemiBold, tick numbers Thin) ----------------
_FIRA_DIR = os.path.expanduser("~/.local/share/fonts")


def _ensure_fira() -> bool:
    """Register the Fira Sans weights (Thin/Regular/SemiBold) with matplotlib.

    Returns True iff the family is available afterwards. Missing files fall back
    to the default sans-serif silently, so the figures still render off-machine."""
    for w in ("Thin", "Regular", "Medium", "SemiBold"):
        p = os.path.join(_FIRA_DIR, f"FiraSans-{w}.ttf")
        if os.path.exists(p):
            try:
                _fm.fontManager.addfont(p)
            except Exception:
                pass
    return any(f.name == "Fira Sans" for f in _fm.fontManager.ttflist)


def apply_rc() -> None:
    """Global rcParams for camera-ready figures (editable PDF text).

    Typeface is Fira Sans: axis LABELS render SemiBold (``axes.labelweight``) and
    tick NUMBERS render Regular (the base ``font.weight``) -- ONE step up from the
    original hairline Thin, which vanished when a panel is scaled to ~0.3\\linewidth
    in the paper. Medium/Bold were tried and read as far too heavy."""
    fira = _ensure_fira()
    family = (["Fira Sans", "DejaVu Sans", "sans-serif"] if fira
              else ["DejaVu Sans", "sans-serif"])
    plt.rcParams.update({
        "font.family": family,
        "font.weight": "regular",       # tick numbers -> Fira Sans Regular
        "axes.labelweight": "semibold",  # x/y axis labels -> Fira Sans SemiBold
        "axes.titleweight": "regular",
        "font.size": 14,
        "axes.labelsize": 15.5,
        "axes.titlesize": 15,
        "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5,
        "legend.fontsize": 12.5,
        "figure.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        # mathtext (e.g. the rho-KG label) rendered in the house family instead of
        # matplotlib's default DejaVu, so a math label sits flush with plain ones.
        "mathtext.fontset": "custom",
        "mathtext.rm": family[0],
        "mathtext.it": family[0],
        "mathtext.bf": f"{family[0]}:bold",
        "mathtext.sf": family[0],
        "mathtext.tt": family[0],
        "mathtext.cal": family[0],
        "mathtext.default": "regular",
        "pdf.fonttype": 42,     # embed TrueType -> editable/searchable text
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_ax(ax) -> None:
    """Shared axis chrome: light surface, y-grid only, two muted spines."""
    ax.set_facecolor(SURFACE)
    ax.set_axisbelow(True)
    ax.grid(True, which="major", axis="y", color=GRID, lw=0.7, zorder=0)
    ax.grid(False, axis="x")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
        ax.spines[sp].set_linewidth(1.1)
    # black axis spines + tick marks kept THIN (a heavier frame reads as clutter);
    # tick NUMBERS stay muted for a calm hierarchy, one weight up from Thin (apply_rc).
    ax.tick_params(color=AXIS, labelcolor=INK_MUTED, labelsize=12.5,
                   width=1.0, length=4)


def band(ax, x, Y, color, *, lw, ls="-", fill=True, alpha=0.15,
         stat="mean", floor=None, label=None, z=3, smooth=None,
         marker=None, markevery=0.1, ms=7.0):
    """Plot the central trend of ``Y`` (seeds x steps) with an uncertainty band.

    stat='mean' -> mean +- 1 s.e.; stat='median' -> median with IQR.
    ``floor`` clamps the band lower edge (for log-y regret plots).
    ``smooth`` is the moving-average width applied per seed before aggregation;
    ``None`` uses the module-level ``SMOOTH_W`` (pass ``smooth=1`` to force raw,
    e.g. for pool-size panels). ``marker`` (with sparse ``markevery``) tags a
    monochrome baseline so it is identifiable without colour. Returns the central
    curve.
    """
    Y = _smooth(Y, SMOOTH_W if smooth is None else smooth)
    if stat == "median":
        c = np.median(Y, 0)
        lo, hi = np.percentile(Y, 25, 0), np.percentile(Y, 75, 0)
    else:
        c = Y.mean(0)
        se = Y.std(0, ddof=1) / np.sqrt(Y.shape[0])
        lo, hi = c - se, c + se
    if floor is not None:
        lo = np.maximum(lo, floor)
    ax.plot(x, c, color=color, lw=lw, ls=ls, label=label, zorder=z,
            solid_capstyle="round", marker=marker,
            markevery=(markevery if marker else None), markersize=ms,
            markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.5)
    if fill:
        ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0, zorder=z - 2)
    return c


# --- leading-plateau trim ----------------------------------------------------
# Regret traces sit flat on their initial-design value until BO starts improving
# the incumbent. That flat lead-in wastes horizontal space, so plots start a few
# steps before the ours curve first departs from its plateau. Toggle/ tune here.
TRIM_PLATEAU = True
TRIM_PAD = 2       # plateau steps kept to the left of the first ours move
TRIM_FRAC = 0.04   # "moved" = descended this fraction of the ours total drop


def plateau_end(*mean_curves) -> int:
    """Start index for a regret plot: the earliest step at which any supplied
    ours seed-mean curve has descended ``TRIM_FRAC`` of its total drop, minus
    ``TRIM_PAD`` (clamped >= 0). Returns 0 when ``TRIM_PLATEAU`` is off or no
    curve moves, so callers can always slice ``[:, i0:]`` safely."""
    if not TRIM_PLATEAU:
        return 0
    starts = []
    for c in mean_curves:
        c = np.asarray(c, float)
        if c.size == 0:
            continue
        span = c[0] - np.nanmin(c)
        if span <= 0:
            continue
        below = np.where(c < c[0] - TRIM_FRAC * span)[0]
        if len(below):
            starts.append(int(below[0]))
    return max(min(starts) - TRIM_PAD, 0) if starts else 0


# --- budget axis + panel title ----------------------------------------------
# The recommender-regret trajectories (incumbent_cvar_by_rule / incumbent_true_cvar)
# have length n_init + n_iters: the first n_init entries are a FLAT plateau -- the
# post-initial-design recommendation, replicated once per initial point so the trace
# aligns with X_full (one entry per cumulative evaluation). Index j therefore maps to
# budget j+1 (total evaluations). SHOW_INIT keeps the last few initial-design evals
# visible on the left before the BO curve departs, so the plateau -> descent handoff
# is legible instead of being trimmed away entirely.
SHOW_INIT = 4           # trailing initial-design evaluations kept visible before BO


def budget_axis(n, n_init):
    """(i0, x) for a regret panel whose length-``n`` trace carries ``n_init`` flat
    initial-design snapshots at the front. Keeps the last ``SHOW_INIT`` of them
    visible so the plateau -> descent handoff is legible; ``x`` is the true
    cumulative-evaluation budget (index+1)."""
    i0 = max(0, int(n_init) - SHOW_INIT)
    return i0, np.arange(i0, n) + 1


def bo_start_line(ax, n_init):
    """Dotted reference at the initial-design / BO boundary (budget = n_init)."""
    ax.axvline(int(n_init) + 0.5, color=SPINE, lw=1.0, ls=":", zorder=0)


def panel_title(ax, text):
    """Canonical centered task title for a budget-performance panel."""
    ax.set_title(text, fontsize=18, color=INK, loc="center", pad=6,
                 fontweight="semibold")


def nice_log_yaxis(ax, mantissas=(1, 2, 3, 5)) -> None:
    """Label a log y-axis at 1-2-3-5 x 10^k within the data range.

    Call AFTER all data is plotted (needs the final ylim). Fixes the common
    'only 10^0 is labelled' problem on narrow-range log regret plots.
    """
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    if not (lo > 0 and hi > lo):
        return
    k0, k1 = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    ticks = [m * 10.0 ** k for k in range(k0, k1 + 1) for m in mantissas
             if lo <= m * 10.0 ** k <= hi]
    if len(ticks) >= 2:
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(_fmt_log))
    ax.yaxis.set_minor_locator(ticker.NullLocator())


def _fmt_log(v, _pos=None):
    if v <= 0:
        return ""
    if v >= 1:
        return f"{v:g}"
    return f"{v:g}"


def handle(method, *, ls="-", lw=None):
    """A Line2D legend handle for ``method`` using canonical colour + label."""
    if lw is None:
        lw = LW_HERO if method in ("transfer_ucb", "transfer_ucb_ru_elim", "transfer_ucb_tail") else 1.8
    return Line2D([], [], color=C[method], lw=lw, ls=ls, label=L[method])


def _legend_text_regular(*legends) -> None:
    """Bump legend ENTRY text to Medium so it stays legible under the Thin base
    weight (titles keep their own explicit weight)."""
    for leg in legends:
        for t in leg.get_texts():
            t.set_fontweight("medium")


def legend_above(fig_or_ax, handles, *, y=1.005, ncol=None) -> None:
    """Single-row frameless legend centred above the axes."""
    leg = fig_or_ax.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, y),
        ncol=ncol or len(handles), frameon=False, fontsize=9, labelcolor=INK,
        handlelength=2.0, columnspacing=1.4, borderaxespad=0)
    _legend_text_regular(leg)


def _lw_for(m):
    if m in ("transfer_ucb", "transfer_ucb_ru_elim", "transfer_ucb_tail"):
        return LW_HERO
    return 1.8


def legend_split(ax, ours_methods, base_methods, *, y=1.015, row_gap=0.155) -> None:
    """Two titled, frameless legends STACKED above the axes -- 'ours' (top row)
    over 'baselines' (row nearest the plot) -- so provenance is unambiguous and
    the legend never collides on a narrow paper-width canvas. ours entries are
    solid & canonical-weight; baselines dashed & thin. Titles drop the redundant
    'ours — ' prefix from the ours labels."""
    def h(m, *, ours):
        ls = "-" if ours else DASH.get(m, "-")
        lab = L[m].replace("ours — ", "") if ours else L[m]
        return Line2D([], [], color=C[m], lw=_lw_for(m) if ours else LW_BASE,
                      ls=ls, label=lab)

    # baselines: lower row (closest to the axes)
    leg_b = ax.legend(
        handles=[h(m, ours=False) for m in base_methods], loc="lower left",
        bbox_to_anchor=(0.0, y), ncol=len(base_methods), frameon=False,
        fontsize=12, labelcolor=INK, handlelength=2.2, columnspacing=1.1,
        title="baselines", title_fontsize=12.5, borderaxespad=0)
    leg_b.get_title().set(color=INK, fontweight="bold")
    leg_b._legend_box.align = "left"
    ax.add_artist(leg_b)

    # ours: upper row, offset above the baselines block
    leg_o = ax.legend(
        handles=[h(m, ours=True) for m in ours_methods], loc="lower left",
        bbox_to_anchor=(0.0, y + row_gap), ncol=len(ours_methods), frameon=False,
        fontsize=12, labelcolor=INK, handlelength=2.0, columnspacing=1.2,
        title="ours", title_fontsize=12.5, borderaxespad=0)
    leg_o.get_title().set(color=INK, fontweight="bold")
    leg_o._legend_box.align = "left"
    ax.add_artist(leg_o)
    _legend_text_regular(leg_o, leg_b)
    # Return both legends so callers can pass them to savefig(bbox_extra_artists=...)
    # -- the stacked legend sits above the axes, and tight_layout alone won't keep it
    # inside the saved bbox.
    return leg_o, leg_b


def legend_right(ax, ours_methods, base_methods, *, x=1.03, base_y=None) -> tuple:
    """Single frameless legend to the RIGHT of the axes -- ours entries first
    (canonical weight), then the marker-tagged baselines. No 'ours'/'baselines'
    group titles: the method labels alone identify each line. ``base_y`` is
    accepted for signature compatibility but unused. Returns a 1-tuple so the
    caller can pass it to savefig(bbox_extra_artists=...)."""
    def h(m, *, ours):
        ls = "-" if ours else DASH.get(m, "-")
        lab = L[m].replace("ours — ", "") if ours else L[m]
        mk = None if ours else MARKER.get(m)   # markers ID the monochrome baselines
        return Line2D([], [], color=C[m], lw=_lw_for(m) if ours else LW_BASE,
                      ls=ls, marker=mk, markersize=8, markerfacecolor=C[m],
                      markeredgecolor="white", markeredgewidth=0.5, label=lab)

    handles = ([h(m, ours=True) for m in ours_methods]
               + [h(m, ours=False) for m in base_methods])
    leg = ax.legend(                             # vertically centred on the axes
        handles=handles, loc="center left", bbox_to_anchor=(x, 0.5), ncol=1,
        frameon=False, fontsize=12, labelcolor=INK, handlelength=2.0,
        borderaxespad=0)
    leg._legend_box.align = "left"
    ax.add_artist(leg)
    # only the ours entries (first in the handle list) are bold; baselines stay medium
    n_ours = len(ours_methods)
    for i, t in enumerate(leg.get_texts()):
        t.set_fontweight("bold" if i < n_ours else "normal")
    return (leg,)


def legend_panel(ours_methods, base_methods, stem, *, dpi=190, split=None) -> None:
    """Render the shared legend to its own file (``{stem}.png`` + ``.pdf``),
    trimmed tight. ALL methods (ours first, then baselines) sit on ONE row with
    no group titles -- ours is the coloured hero line, baselines the grayscale
    ramp, all solid. ``split`` is accepted but ignored (kept for call-site
    compatibility)."""
    del split
    methods = list(ours_methods) + list(base_methods)
    ours_set = set(ours_methods)

    def h(m):
        ours = m in ours_set
        lab = L[m].replace("ours — ", "")
        mk = None if ours else MARKER.get(m)
        return Line2D([], [], color=C[m], lw=_lw_for(m) if ours else LW_BASE,
                      ls="-", marker=mk, markersize=8, markerfacecolor=C[m],
                      markeredgecolor="white", markeredgewidth=0.5, label=lab)

    fig = plt.figure(figsize=(11.0, 0.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    leg = ax.legend(
        handles=[h(m) for m in methods], loc="center", bbox_to_anchor=(0.5, 0.5),
        ncol=len(methods), frameon=False, fontsize=12, labelcolor=INK,
        handlelength=2.0, columnspacing=1.4, borderaxespad=0)
    ax.add_artist(leg)
    # only the ours entries (first in the list) are bold; baselines stay medium
    n_ours = len(ours_methods)
    for i, t in enumerate(leg.get_texts()):
        t.set_fontweight("bold" if i < n_ours else "normal")

    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=dpi, bbox_inches="tight",
                    bbox_extra_artists=(leg,), facecolor=SURFACE)
    plt.close(fig)
