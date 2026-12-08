"""Reactor thermal-runaway scale-up transfer CVaR problem.

0-D cooled/isoperibolic batch reactor. Task index = reactor SCALE via the
Stanton (cooling) number St ~ A/V ~ 1/radius: bench reactors self-cool and are
physically runaway-blind, plant reactors ignite in the disturbance tail. The
source fleet spans a bench->plant scale ladder (ST_LADDER); the plant is the LOO
target. See docs/superpowers/specs/2026-07-09-reactor-runaway-transfer-design.md.
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import torch
from torch import Tensor
from scipy.integrate import solve_ivp

from ccvar_bo.core.alpha import recipe_to_bot
from ccvar_bo.core.cvar import risk_aggregate_np
from ccvar_bo.problems._transfer import ExpertTheta, fit_expert_theta
from ccvar_bo.problems.base import CVaRProblem

warnings.filterwarnings("ignore")

# --- dimensionless physics constants (calibrated; see plan Global Constraints) --
GAMMA = 20.0
B_NOM = 12.0
TAU_END = 1.0
THETA_CRIT = 3.0
THETA_CAP = 60.0
MAX_STEP = 0.02

DA_RANGE = (0.02, 0.12)
CHI_RANGE = (0.6, 3.0)
C0_RANGE = (0.8, 1.4)
DB_RANGE = (0.0, 0.6)
PHI_RANGE = (0.0, 0.4)
TH0_RANGE = (0.0, 0.3)

ST_LADDER = [12.0, 10.0, 8.5, 7.0, 6.0, 5.0, 4.2, 3.5, 2.8, 2.2]
TARGET_SCALE = 9

A_DA = 2.0
A_C0 = 1.0
B_CHI = 0.7
LAMBDA = 1.0
KAPPA = 2.0

N_OFFLINE = 150
LS_MIN = 0.05
M_ATOMS = 256

# --- grounded disturbance distribution P_W (spec 2026-07-14) -----------------
# theta0 = routine control noise (NOT a fault); dB = feed-impurity exotherm tail
# (~10%); phi = cooling-fault tail (~5%); common-cause p_cc trips both -> the
# rare (~1.8%) runaway corner. Grounded in CCPS-LOPA / Barton&Nolan / double-
# jeopardy reasoning; see the design spec for citations and honest caveats.
_SIGMA_TH0 = 0.20            # half-normal routine-noise scale (normalized)
_FAULT_NEAR_SIGMA = 0.08     # on-spec / healthy mass near 0 for dB, phi
_DB_TAIL_FRAC = 0.10         # impurity upper-tail fraction
_PHI_TAIL_FRAC = 0.05        # cooling degraded/severe-tail fraction
_TAIL_LO, _TAIL_HI = 0.40, 1.0
_P_CC = 0.015                # common-cause (utility failure trips both)
_CC_LO, _CC_HI = 0.60, 1.0

_POOL_KERNELS = ("matern_1.5", "matern_2.5", "rbf")   # 3/3/3 across 9 LOO sources


def _lin(u: float, rng: tuple[float, float]) -> float:
    """Map a normalized coord u in [0,1] to the physical range rng."""
    return rng[0] + float(u) * (rng[1] - rng[0])


def _simulate(da: float, chi: float, c0: float, dB: float, phi: float,
              th0: float, st: float) -> tuple[float, float]:
    """Integrate the cooled-batch ODE; return (T_max, X_final).

    dtheta/dtau = B_NOM*Q*Da*(1-X)*exp(theta/(1+theta/gamma)) - St_eff*theta
    dX/dtau     =        Da*(1-X)*exp(theta/(1+theta/gamma))
    with Q = c0*(1+dB) (heat-release amplitude), St_eff = St*chi*(1-phi),
    coolant at theta = 0, initial theta(0)=th0, X(0)=0.
    """
    Q = c0 * (1.0 + dB)
    st_eff = st * chi * (1.0 - phi)

    def rhs(t, y):
        th, X = y
        X = min(max(X, 0.0), 1.0)
        k = np.exp(th / (1.0 + th / GAMMA))
        rate = da * (1.0 - X) * k
        return [B_NOM * Q * rate - st_eff * th, rate]

    sol = solve_ivp(rhs, (0.0, TAU_END), [th0, 0.0], method="LSODA",
                    rtol=1e-6, atol=1e-8, max_step=MAX_STEP)
    if not sol.success or sol.y.size == 0:
        return THETA_CAP, 1.0
    t_max = float(np.clip(sol.y[0], -1.0, THETA_CAP).max())
    x_final = float(min(max(sol.y[1, -1], 0.0), 1.0))
    return t_max, x_final


def _eta(t_max: float) -> float:
    """Continuous criticality metric: eta = T_max / T_max_crit (eta>=1 => runaway)."""
    return t_max / THETA_CRIT


def _objective(da: float, chi: float, c0: float, dB: float, phi: float,
               th0: float, st: float) -> float:
    """f at physical params, reactor scale st. Large = bad (minimization)."""
    t_max, _ = _simulate(da, chi, c0, dB, phi, th0, st)
    eta = _eta(t_max)
    # cost: reward throughput (high Da, high c0), price cooling capacity (high chi)
    u_da = (da - DA_RANGE[0]) / (DA_RANGE[1] - DA_RANGE[0])
    u_chi = (chi - CHI_RANGE[0]) / (CHI_RANGE[1] - CHI_RANGE[0])
    u_c0 = (c0 - C0_RANGE[0]) / (C0_RANGE[1] - C0_RANGE[0])
    c_op = A_DA * (1.0 - u_da) + A_C0 * (1.0 - u_c0) + B_CHI * u_chi
    penalty = LAMBDA * float(np.logaddexp(0.0, KAPPA * (eta - 1.0)))  # softplus, overflow-safe
    return c_op + penalty


def _f_norm(u_x, u_w, st: float) -> float:
    """Objective from NORMALIZED design/env coords (each in [0,1]^3)."""
    da = _lin(u_x[0], DA_RANGE)
    chi = _lin(u_x[1], CHI_RANGE)
    c0 = _lin(u_x[2], C0_RANGE)
    dB = _lin(u_w[0], DB_RANGE)
    phi = _lin(u_w[1], PHI_RANGE)
    th0 = _lin(u_w[2], TH0_RANGE)
    return _objective(da, chi, c0, dB, phi, th0, st)


def _fit_expert(st: float, seed: int, name: str, ls_min: float,
                kernel: str = "matern_2.5") -> ExpertTheta:
    """Fit one offline source expert at reactor scale ``st`` on N_OFFLINE random
    (x, w) draws. Guarded: a failed MLE fit falls back to a neutral ExpertTheta."""
    r = np.random.default_rng(seed + int(st * 1000))
    Z = r.random((N_OFFLINE, 6))
    y = np.array([_f_norm(Z[i, :3], Z[i, 3:], st) for i in range(N_OFFLINE)])
    Z_t = torch.as_tensor(Z, dtype=torch.double)
    y_t = torch.as_tensor(y, dtype=torch.double)
    try:
        return fit_expert_theta(Z_t, y_t, 6, name=name, ls_min=ls_min, kernel=kernel)
    except Exception:
        return ExpertTheta(name, torch.full((6,), 0.3, dtype=torch.double),
                           1.0, 1e-2, kernel=kernel)


_REACTOR_RECIPE_ALPHA = 0.02    # FRACTION-of-worst (recipe_to_bot -> bot 0.98 -> true_cvar
                                # k=6 = worst-2% rare tail); matches exp_reactor_bo.yaml recipe_alpha
_BO_N_INIT = 8
# Snapshot the source BO trajectory at these budgets (iters on top of _BO_N_INIT).
# A 30-iter snapshot is a data-poor OVERSMOOTHER; a 120-iter one is mature (matches
# the microgrid budgets -- 80 iters under-fit the sources -> noisy ell_w ladder).
# The spread gives the pool diversity along the fit-maturity axis oversmoothing lives on.
_BO_SNAPSHOT_BUDGETS = (30, 60, 120)
_BO_EXPERT_CACHE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "reactor_bo_experts"))


def _bo_expert_cache_path(target: int, alpha: float) -> str:
    snaps = "-".join(str(b) for b in _BO_SNAPSHOT_BUDGETS)
    return os.path.join(_BO_EXPERT_CACHE_DIR, f"target{target}_alpha{alpha:g}_snap{snaps}.pkl")


def _bo_source_snapshots(idx: int, *, seed: int, ls_min: float, alpha: float,
                         kernel: str = "matern_2.5",
                         budgets=_BO_SNAPSHOT_BUDGETS) -> list[ExpertTheta]:
    """Transfer experts from ONE real CVaR-BO run on the source at scale ``idx``,
    snapshotted at several budgets. Runs ``rho_ucb`` for ``max(budgets)`` iters once,
    then fits the transfer GP on each PREFIX of ``(X_full, Y_full)`` -- the GP you'd
    have had at that budget. Bench sources never ignite, so the run concentrates on
    the aggressive optimum and earlier prefixes oversmooth. Members: ``scale{idx}@{b}``."""
    from ccvar_bo.core.loop import compute_oracle, run_bo   # lazy: avoid import cycle

    src = ReactorRunawayCVaR(target_scale=idx, fit_experts=False)
    oracle = compute_oracle(src, alpha)
    res = run_bo(src, "rho_ucb", seed=seed, alpha=alpha,
                 n_init=_BO_N_INIT, n_iters=max(budgets), oracle_cache=oracle)
    Z_all = res.X_full.to(dtype=torch.double)
    y_all = res.Y_full.to(dtype=torch.double)
    out: list[ExpertTheta] = []
    for b in budgets:
        n = _BO_N_INIT + b
        th = fit_expert_theta(Z_all[:n], y_all[:n], 6, name=f"scale{idx}@{b}",
                              ls_min=ls_min, kernel=kernel)
        out.append(th)
    return out


def build_bo_expert_pool(target: int = TARGET_SCALE, *, ls_min: float = LS_MIN,
                         seed: int = 0, save: bool = True,
                         skip_existing: bool = False) -> list[ExpertTheta]:
    """Build (and optionally cache) the leave-one-out BO-sourced expert pool for
    ``target`` -- 9 sources x len(_BO_SNAPSHOT_BUDGETS) snapshots. EXPENSIVE (one BO
    run per source); pre-build once, load via :func:`_load_bo_expert_pool`. 3-kernel
    round-robin across sources (matches the recipe-port fleet diversity)."""
    import pickle

    alpha = recipe_to_bot(_REACTOR_RECIPE_ALPHA)
    p = _bo_expert_cache_path(target, alpha)
    if skip_existing and os.path.exists(p):
        with open(p, "rb") as f:
            cached = pickle.load(f)
        if cached:                      # only trust a NON-empty cache; an empty pkl
            return cached               # is a poisoned artifact of a failed build
        print(f"reactor BO-expert cache {p} is empty; rebuilding",
              file=sys.stderr, flush=True)

    sources = sorted(i for i in range(len(ST_LADDER)) if i != target)
    experts: list[ExpertTheta] = []
    failures: list[int] = []
    for j, si in enumerate(sources):
        kern = _POOL_KERNELS[j % len(_POOL_KERNELS)]
        try:
            snaps = _bo_source_snapshots(si, seed=seed + si, ls_min=ls_min,
                                         alpha=alpha, kernel=kern)
        except Exception as e:   # noqa: BLE001 -- one bad source must not abort the pool
            # stderr, NOT warnings.warn: this module calls warnings.filterwarnings
            # ("ignore") at import, which would silently swallow the failure signal.
            print(f"reactor BO-expert scale{si} failed: {e}", file=sys.stderr, flush=True)
            failures.append(si)
            continue
        for th in snaps:
            th.ls = th.ls.clamp_min(ls_min)
        experts.extend(snaps)
    if not experts:                     # every source failed: raise instead of caching an
        raise RuntimeError(             # empty pool, which would silently poison _load
            f"reactor BO-expert build (target={target}) produced 0 experts; "
            f"all {len(sources)} sources failed ({failures}). See stderr above.")
    if save:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump(experts, f)
    return experts


def _load_bo_expert_pool(target: int = TARGET_SCALE,
                         budgets=_BO_SNAPSHOT_BUDGETS) -> list[ExpertTheta]:
    """Load the cached BO snapshot pool, keeping only members at the requested budgets."""
    import pickle

    alpha = recipe_to_bot(_REACTOR_RECIPE_ALPHA)
    p = _bo_expert_cache_path(target, alpha)
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"BO-sourced expert cache missing: {p}\n"
            f"Pre-build it first: python experiments/build_reactor_bo_experts.py")
    with open(p, "rb") as f:
        experts = pickle.load(f)
    keep = {int(b) for b in budgets}
    return [th for th in experts if int(th.name.split("@")[1]) in keep]


class ReactorRunawayCVaR(CVaRProblem):
    """0-D cooled batch reactor, thermal-runaway CVaR (d_x=3, d_w=3).

    Task = reactor SCALE (St ~ 1/r). Sources = the scale ladder minus the target;
    the target defaults to the plant (lowest St). Exposes ``self.expert_thetas``.
    """

    name = "reactor_runaway"
    cache_oracle = True   # opt into run.py's disk oracle cache (oracle is pool-independent)

    def __init__(self, target_scale: int = TARGET_SCALE,
                 sources: list[int] | None = None, m_atoms: int = M_ATOMS,
                 fit_experts: bool = True, include_oracle_expert: bool = False,
                 bad_expert_ls: float | None = None, ls_min: float = LS_MIN,
                 expert_source: str = "uniform",
                 bo_expert_budgets: tuple = _BO_SNAPSHOT_BUDGETS,
                 pool_subsample_k: int | None = None,
                 pool_subsample_seed: int = 42,
                 **kwargs) -> None:
        self._target_scale = target_scale
        # all reactor variants at this scale share ONE oracle (objective is pool-independent)
        self.oracle_cache_key = f"reactor_target{target_scale}"
        self._st_target = ST_LADDER[target_scale]
        self._ls_min = ls_min
        self._expert_source = expert_source
        self._bo_expert_budgets = tuple(bo_expert_budgets)
        self._sources = (list(sources) if sources is not None
                         else [i for i in range(len(ST_LADDER)) if i != target_scale])
        super().__init__(m_atoms=m_atoms, **kwargs)   # calls _make_atoms
        self.expert_thetas: list[ExpertTheta] = []
        if fit_experts and expert_source == "bo":
            # Realistic transfer sources: each expert = a completed CVaR-BO run on a
            # source scale (acquisition-driven, tail-sparse), loaded from the pre-built
            # cache. See build_bo_expert_pool / experiments/build_reactor_bo_experts.py.
            for th in _load_bo_expert_pool(self._target_scale, self._bo_expert_budgets):
                th.ls = th.ls.clamp_min(ls_min)
                self.expert_thetas.append(th)
        elif fit_experts:
            for j, si in enumerate(self._sources):
                th = _fit_expert(ST_LADDER[si], seed=0,
                                 name=f"scale{si}", ls_min=ls_min,
                                 kernel=_POOL_KERNELS[j % len(_POOL_KERNELS)])
                self.expert_thetas.append(th)
            if include_oracle_expert:
                th = _fit_expert(self._st_target, seed=7,
                                 name="oracle", ls_min=ls_min)
                self.expert_thetas.append(th)
            if bad_expert_ls is not None:
                noise_med = float(np.median([t.noise for t in self.expert_thetas])) \
                    if self.expert_thetas else 1e-2
                self.expert_thetas.append(ExpertTheta(
                    "oversmooth",
                    torch.full((6,), float(bad_expert_ls), dtype=torch.double),
                    1.0, noise_med, kernel="matern_2.5"))
        # Subsample the pool to K members for the K-sensitivity ablation. Sorted by
        # name after sampling for deterministic ordering (prevents any positional bias).
        if pool_subsample_k is not None and 0 < pool_subsample_k < len(self.expert_thetas):
            import random as _random
            rng = _random.Random(pool_subsample_seed)
            self.expert_thetas = sorted(
                rng.sample(self.expert_thetas, pool_subsample_k),
                key=lambda t: t.name,
            )

    # --- bounds -----------------------------------------------------------
    def _bounds_design(self) -> Tensor:
        return torch.stack([torch.zeros(3, dtype=torch.double),
                            torch.ones(3, dtype=torch.double)])

    def _bounds_env(self) -> Tensor:
        return torch.stack([torch.zeros(3, dtype=torch.double),
                            torch.ones(3, dtype=torch.double)])

    # --- P_W atoms: literature-grounded rare-tail disturbance (spec 2026-07-14) --
    def _make_atoms(self, m: int) -> Tensor:
        g = np.random.default_rng(0)

        def _tail_mix(near_sigma: float, tail_frac: float, lo: float, hi: float):
            out = np.abs(g.normal(0.0, near_sigma, m))
            is_tail = g.random(m) < tail_frac
            out[is_tail] = g.uniform(lo, hi, is_tail.sum())
            return np.clip(out, 0.0, 1.0)

        dB = _tail_mix(_FAULT_NEAR_SIGMA, _DB_TAIL_FRAC, _TAIL_LO, _TAIL_HI)
        phi = _tail_mix(_FAULT_NEAR_SIGMA, _PHI_TAIL_FRAC, _TAIL_LO, _TAIL_HI)
        th0 = np.clip(np.abs(g.normal(0.0, _SIGMA_TH0, m)), 0.0, 1.0)
        cc = g.random(m) < _P_CC                     # common-cause: trip both
        dB[cc] = g.uniform(_CC_LO, _CC_HI, cc.sum())
        phi[cc] = g.uniform(_CC_LO, _CC_HI, cc.sum())
        atoms = np.stack([dB, phi, th0], axis=1)
        return torch.as_tensor(atoms, dtype=self.dtype, device=self.device)

    # --- evaluation -------------------------------------------------------
    def _eval_joint(self, X_joint: Tensor) -> Tensor:
        X = X_joint.detach().to(dtype=torch.double).reshape(-1, self.d).cpu().numpy()
        out = np.empty(X.shape[0], dtype=float)
        for i in range(X.shape[0]):
            out[i] = _f_norm(X[i, :3], X[i, 3:], self._st_target)
        return torch.as_tensor(out, dtype=self.dtype, device=self.device)

    # --- exact CVaR oracle over the fixed atom set ------------------------
    def true_cvar(self, X_design: Tensor, alpha: float, n_w: int = 0,
                  sobol_seed: int = 0) -> Tensor:
        """Exact ACTIVE-risk oracle over W_atoms (n_w / sobol_seed ignored):
        right-tail (large=bad) risk of the per-atom costs. The measure (CVaR / VaR /
        entropic) follows the process-wide ``set_risk`` selection so the oracle,
        acquisition and metric all use one measure."""
        X = X_design.detach().to(dtype=torch.double).reshape(-1, self.d_x).cpu().numpy()
        W = self.W_atoms.detach().cpu().numpy()
        m = W.shape[0]
        out = np.empty(X.shape[0], dtype=float)
        for i in range(X.shape[0]):
            costs = np.array([_f_norm(X[i], W[j], self._st_target)
                              for j in range(m)])
            out[i] = risk_aggregate_np(costs, alpha)
        return torch.as_tensor(out, dtype=self.dtype, device=self.device)
