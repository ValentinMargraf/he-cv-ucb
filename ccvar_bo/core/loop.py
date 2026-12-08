"""Joint-GP BO loop with CVaR inference-regret tracking."""
from __future__ import annotations

import inspect
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood
from torch import Tensor
from torch.quasirandom import SobolEngine

from ccvar_bo.baselines._misspec import FITTERS
from ccvar_bo.core.metrics import inference_regret
from ccvar_bo.core.seeding import seed_all
from ccvar_bo.problems.base import CVaRProblem

SKIP_LOOP_FIT: set[str] = {
    "rra_ucb", "rra_ucb_3e", "rra_ucb_bw", "rra_ucb_fp", "rra_ucb_kp", "rra_ucb_tr",
    "rra_ucb_5", "rra_ucb_5_fb", "rra_ucb_spike", "rra_ucb_mc", "rra_ucb_fp_med",
    "rra_ucb_fp_mat", "rra_ucb_fp_mat_tied", "rra_ucb_fp_tied", "rra_ucb_mc_saas",
}


@dataclass
class BOResult:
    """Persisted result of one BO run."""

    method: str
    seed: int
    problem: str
    alpha: float
    X_full: Tensor
    Y_full: Tensor
    incumbents_x: Tensor
    incumbent_true_cvar: Tensor
    wall_seconds_per_iter: list[float] = field(default_factory=list)
    # Hyperparameter-elimination diagnostics (populated for pool methods like
    # rra_ucb*; empty otherwise). Together these give a full per-step audit trail
    # for post-hoc ablations: which member was chosen in each role, and exactly
    # when (and on which side) each was eliminated.
    #   elim_history:     [{"iter","member","side"}, ...]  elimination events
    #   theta_history:    optimistic member (theta_t) chosen per step
    #   vartheta_history: pessimistic member (vartheta_t) chosen per step
    #   theta_surv:       members still surviving at the end of the run
    elim_history: list = field(default_factory=list)
    theta_history: list = field(default_factory=list)
    vartheta_history: list = field(default_factory=list)
    theta_surv: list = field(default_factory=list)
    # Transfer-baseline provenance (populated for transfer_select_* / transfer_bma_ucb;
    # empty for pool methods and single-GP baselines). selected_expert_history: the
    # argmax-log-evidence expert NAME picked each step by HARD selection. bma_weight_history:
    # the softmax-evidence weight vector {expert_name: w_k} each step for SOFT averaging.
    # Lets the post-mortem show WHY a baseline ties (select locks an oversmoother? BMA
    # dilutes the tail-resolving member?) -- the counterpart to our theta_history.
    selected_expert_history: list = field(default_factory=list)
    bma_weight_history: list = field(default_factory=list)
    # Single-GP-baseline diagnostic (populated for rho_ucb/rho_ts/rho_kg etc.;
    # empty for pool methods). One {"ell_x","ell_w","outputscale","noise"} snapshot
    # of the MLE-fitted kernel per fit (init fit + one per BO iter). Shows whether
    # MLE inflates ell_w and what ell_x it picks.
    lengthscale_history: list = field(default_factory=list)
    # Credal-set diagnostic (populated for the MCMC/SAASBO pool methods rra_ucb_mc*;
    # empty for single-GP baselines). The frozen credal set is fit ONCE on the init
    # design, so this is a single snapshot: one {"label","ell_x","ell_w","outputscale"}
    # per set member. The counterpart to lengthscale_history -- lets us contrast the
    # set's (regularized) ell_w against the MLE baseline's (inflated) ell_w.
    pool_lengthscales: list = field(default_factory=list)
    # Recommender-ablation diagnostic (populated for pool methods registered in
    # MULTI_RULE_RECOMMENDERS; empty otherwise). {rule: [true-CVaR trajectory]} for
    # every return rule (medoid / mean / median / pessimistic / pessimistic_band),
    # all scored from the SAME run -- the recommendation never changes the queried
    # points -- so we can read off which return strategy gives the lowest regret.
    incumbent_cvar_by_rule: dict = field(default_factory=dict)
    # Recommendation PROVENANCE (populated for pool methods in MULTI_RULE_RECOMMENDERS;
    # empty otherwise). {rule: [pool-member label per step]} -- which credal-set member
    # each rule's recommended x_hat traces to. Read alongside incumbent_cvar_by_rule to
    # see whether the winning recommendation comes from the minority short-ell_w tail-
    # resolving member (the credal-set mechanism) or from the oversmoothers.
    incumbent_src_by_rule: dict = field(default_factory=dict)
    # Refresh audit (rra_ucb_mc_saas_rf only): one entry per member ADDED at a
    # mid-run MCMC refresh -- {"iter","label","ell_w","ell_x_med","novelty"}. Lets
    # us check whether a refresh on accumulated data actually drew a sharp (small
    # ell_w) member that the frozen init pool could not.
    refresh_log: list = field(default_factory=list)


def _initial_sobol(
    problem: CVaRProblem, n_init: int, seed: int
) -> Tensor:
    """Sobol initial design over the joint (x, w) domain."""
    engine = SobolEngine(dimension=problem.d, scramble=True, seed=seed)
    u = engine.draw(n_init, dtype=problem.dtype).to(problem.device)
    # Use the (optionally restricted) initial-design region, not the full bounds.
    lo, hi = problem.init_bounds_joint[0], problem.init_bounds_joint[1]
    return lo + u * (hi - lo)


def _fit_joint_gp(
    train_X: Tensor, train_Y: Tensor, bounds_joint: Tensor
) -> SingleTaskGP:
    """Fit a joint-GP on (X, Y) with Normalize + Standardize transforms."""
    d = train_X.shape[-1]
    model = SingleTaskGP(
        train_X=train_X,
        train_Y=train_Y.unsqueeze(-1),
        input_transform=Normalize(d=d, bounds=bounds_joint),
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    model.eval()
    return model


def _extract_lengthscales(model, d_x: int, d_w: int) -> dict | None:
    """Pull the fitted ARD lengthscales (+ outputscale, noise) from a single GP,
    split into design (ell_x) and environment (ell_w) blocks. Returns None for
    pool methods (no single model). Lengthscales are in the Normalize-d [0,1]
    input space, so they are directly comparable to the rra_ucb pool's theta
    values -- this is the audit that shows whether MLE inflates ell_w (and what
    ell_x it picks, vs the rra_ucb_fp pool's THETA_FP_X grid)."""
    if model is None:
        return None
    # Fully-Bayesian models (rho_ucb_saas) carry a batched (S, ., d) lengthscale
    # per MCMC sample -- there is no single ARD vector to audit, so skip.
    if getattr(model, "_is_fully_bayesian", False):
        return None
    try:
        cm = model.covar_module
        # ScaleKernel wraps a base_kernel; modern SingleTaskGP uses a bare RBFKernel
        # (lengthscale directly on covar_module, no separate outputscale).
        base = getattr(cm, "base_kernel", cm)
        ls = base.lengthscale.detach().view(-1)
        out: dict = {"ell_x": ls[:d_x].tolist(), "ell_w": ls[d_x:d_x + d_w].tolist()}
        if hasattr(cm, "outputscale"):
            try:
                out["outputscale"] = float(cm.outputscale.detach().view(()))
            except Exception:
                pass
        try:
            out["noise"] = float(model.likelihood.noise.detach().view(-1)[0].item())
        except Exception:
            pass
        return out
    except Exception:
        return None


def _resolve_fitter(method: str):
    """Return the fitter to use for `method`. Misspec method names map to a
    fixed-ell fitter from the FITTERS registry; everything else falls back to
    the default MLE `_fit_joint_gp`."""
    return FITTERS.get(method, _fit_joint_gp)


def _call_proposer(proposer, *, model, problem, X, Y, alpha, method_state, extra_kwargs):
    """Dispatch a proposer call.

    If the proposer accepts a ``state=`` keyword, thread ``method_state`` into
    it. Treat a tuple return as ``(x_next, new_state)``; treat a tensor return
    as ``x_next`` with no state update.
    """
    params = inspect.signature(proposer).parameters
    accepts_var_kw = any(p.kind is p.VAR_KEYWORD for p in params.values())
    # Only forward extra kwargs the proposer actually accepts (e.g. acqf budget
    # knobs like num_restarts/raw_samples reach rho_ucb but are silently dropped
    # for proposers without them), so a shared acqf_options never errors.
    kwargs = {k: v for k, v in extra_kwargs.items() if accepts_var_kw or k in params}
    if "state" in params:
        kwargs["state"] = method_state
    result = proposer(model, problem, X, Y, alpha, **kwargs)
    if isinstance(result, tuple):
        x_next, new_state = result
        return x_next, new_state
    return result, None


def _call_recommender(recommender, *, model, problem, alpha, X, Y, method_state):
    """Same trick for recommenders."""
    params = inspect.signature(recommender).parameters
    kwargs = {"train_X": X, "train_Y": Y}
    if "state" in params:
        kwargs["state"] = method_state
    return recommender(model, problem, alpha, **kwargs)


def run_bo(
    problem: CVaRProblem,
    method: str,
    seed: int,
    alpha: float,
    n_init: int,
    n_iters: int,
    oracle_cache: dict[str, Any] | None = None,
    verbose: bool = False,
    obs_noise_std: float = 1e-3,
    init_X: Tensor | None = None,
    acqf_options: dict[str, Any] | None = None,
) -> BOResult:
    """Run a single BO trajectory and return a ``BOResult``.

    Args:
        problem: Tier-1 CVaR problem instance.
        method: one of ``vanilla_ei``, ``rho_kg``, ``random_search``.
        seed: trajectory seed.
        alpha: CVaR confidence level.
        n_init: number of Sobol initial joint points.
        n_iters: number of BO iterations after init.
        oracle_cache: optional dict with keys ``x_star`` and
            ``true_cvar_oracle`` produced by :func:`compute_oracle`.
        verbose: print per-iteration progress.
        obs_noise_std: stddev of zero-mean Gaussian observation noise added
            to every ``problem.evaluate`` call (initial design AND per-iter).
            Set to 0.0 to recover the prior noise-free behavior. The noise
            stream is seeded deterministically from ``seed`` so multi-seed
            sweeps are reproducible.
        acqf_options: optional kwargs forwarded to the proposer's acquisition
            optimizer (e.g. ``{"num_restarts": 5, "raw_samples": 256}`` to shrink
            the optimize_acqf budget). Keys the proposer does not accept are
            dropped, so this is safe to pass for any method. Defaults to the
            proposer's own defaults (rho_ucb: 20 restarts / 2048 raw samples).
    """
    seed_all(seed)
    obs_noise_gen = torch.Generator().manual_seed(seed * 31 + 7)

    def _maybe_add_noise(y: Tensor) -> Tensor:
        if obs_noise_std <= 0.0:
            return y
        eps = obs_noise_std * torch.randn(
            y.shape, generator=obs_noise_gen,
            dtype=y.dtype, device=y.device,
        )
        return y + eps

    from ccvar_bo.core.dispatch import get_proposer, get_recommender
    from ccvar_bo.baselines.random_search import reset_random_state

    proposer = get_proposer(method)
    if method == "random_search":
        reset_random_state(problem, seed)

    # --- Oracle (dense-MC CVaR) ----------------------------------------
    if oracle_cache is None:
        oracle_cache = compute_oracle(problem, alpha)
    true_cvar_oracle: float = oracle_cache["true_cvar_oracle"]

    # --- Initial design ------------------------------------------------
    # A hardcoded ``init_X`` (n0, d) overrides the Sobol design -- used for the
    # controlled single-seed figure where the initial points are placed by hand
    # to deliberately avoid the tail spike(s). n_init is taken from its length.
    if init_X is not None:
        X = init_X.to(dtype=problem.dtype, device=problem.device)
        n_init = X.shape[0]
    else:
        X = _initial_sobol(problem, n_init=n_init, seed=seed)
    Y = _maybe_add_noise(problem.evaluate(X))

    incumbents_x: list[Tensor] = []
    incumbent_cvar: list[float] = []
    wall: list[float] = []
    lengthscale_history: list = []
    method_state_ref: dict = {"value": None}

    from ccvar_bo.core.dispatch import get_multi_recommender
    _multi_rec = get_multi_recommender(method)
    incumbent_cvar_by_rule: dict[str, list[float]] = {}
    incumbent_src_by_rule: dict[str, list] = {}

    def _log_lengthscales(model) -> None:
        ls = _extract_lengthscales(model, problem.d_x, problem.d_w)
        if ls is not None:
            lengthscale_history.append(ls)

    def _recommend_and_log(model: SingleTaskGP) -> None:
        from ccvar_bo.core.dispatch import get_recommender
        rec = get_recommender(method)
        x_hat = _call_recommender(
            rec,
            model=model, problem=problem, alpha=alpha,
            X=X, Y=Y,
            method_state=method_state_ref["value"],
        )
        incumbents_x.append(x_hat.detach().clone())
        reg = inference_regret(x_hat, true_cvar_oracle, problem, alpha)
        incumbent_cvar.append(reg + true_cvar_oracle)
        # Per-rule recommender ablation (free: the return step never changes the
        # trajectory, so every rule is scored from the same fitted model/state).
        if _multi_rec is not None:
            try:
                x_by_rule, src_by_rule = _call_recommender(
                    _multi_rec,
                    model=model, problem=problem, alpha=alpha,
                    X=X, Y=Y,
                    method_state=method_state_ref["value"],
                )
                for rule, x_r in x_by_rule.items():
                    r_r = inference_regret(x_r, true_cvar_oracle, problem, alpha)
                    incumbent_cvar_by_rule.setdefault(rule, []).append(
                        float(r_r + true_cvar_oracle))
                # Provenance: which pool member each rule's x_hat traces to.
                for rule, src in src_by_rule.items():
                    incumbent_src_by_rule.setdefault(rule, []).append(src)
            except Exception as exc:
                if verbose:
                    print(f"  [{method}] multi-recommender failed: {exc!r}")
        if verbose:
            print(
                f"  [{method} s={seed}] iter={len(incumbents_x):3d} "
                f"regret={reg:+.4f} cvar={incumbent_cvar[-1]:+.4f}"
            )

    # Fit-failure-robust surrogate fit. A misspecified MLE on a hard truth can
    # raise botorch's ModelFittingError (all optimizer restarts fail); rather
    # than crash the run we reuse the last successfully-fit model (i.e. keep the
    # previous hyperparameters) -- a realistic, fair MLE failure mode (it limps
    # on stale hyperparameters) instead of an abort that also breaks parallel runs.
    _last_model_ref: dict = {"value": None}

    def _safe_fit(Xc: Tensor, Yc: Tensor):
        if method in SKIP_LOOP_FIT:
            return None
        fitter = _resolve_fitter(method)
        try:
            m = fitter(Xc, Yc, problem.bounds_joint)
            _last_model_ref["value"] = m
            return m
        except Exception as exc:
            if verbose:
                print(f"  [{method}] fit failed: {exc!r}; reusing last-good model")
            if _last_model_ref["value"] is not None:
                return _last_model_ref["value"]
            try:                       # last resort: stable default MAP fit
                m = _fit_joint_gp(Xc, Yc, problem.bounds_joint)
                _last_model_ref["value"] = m
                return m
            except Exception:
                return None

    # Recommend after the initial design (one snapshot for each of the
    # ``n_init`` initial points, so the regret tensor length matches X_full).
    model = _safe_fit(X, Y)
    _log_lengthscales(model)
    for _ in range(n_init):
        _recommend_and_log(model)

    # --- BO iterations -------------------------------------------------
    for it in range(n_iters):
        t0 = time.perf_counter()
        kwargs: dict[str, Any] = dict(acqf_options or {})
        if method == "random_search":
            kwargs["seed"] = seed
        try:
            x_next, new_state = _call_proposer(
                proposer,
                model=model,
                problem=problem,
                X=X, Y=Y,
                alpha=alpha,
                method_state=method_state_ref["value"],
                extra_kwargs=kwargs,
            )
            if new_state is not None:
                method_state_ref["value"] = new_state
        except Exception as exc:
            if verbose:
                print(f"  [{method}] proposer failed at iter {it}: {exc!r}")
            # Fallback to a uniform random joint point so the loop keeps going.
            engine = SobolEngine(
                dimension=problem.d, scramble=True, seed=seed * 7919 + it
            )
            u = engine.draw(1, dtype=problem.dtype).to(problem.device)
            lo, hi = problem.bounds_joint[0], problem.bounds_joint[1]
            x_next = lo + u * (hi - lo)

        y_next = _maybe_add_noise(problem.evaluate(x_next))
        X = torch.cat([X, x_next], dim=0)
        Y = torch.cat([Y, y_next], dim=0)

        model = _safe_fit(X, Y)
        _log_lengthscales(model)
        _recommend_and_log(model)
        wall.append(time.perf_counter() - t0)

    incumbents_x_t = torch.stack(incumbents_x, dim=0)
    incumbent_cvar_t = torch.tensor(incumbent_cvar, dtype=problem.dtype)
    ms = method_state_ref["value"] or {}
    # Snapshot the frozen credal set's per-member lengthscales (pool methods only).
    # Members are (label, ell_vector, outputscale) in the Normalize-d [0,1] space.
    pool_ls: list = []
    for member in (ms.get("_mc_theta") or []):
        try:
            label, ell, os_ = member
            ell = list(ell)
            pool_ls.append({
                "label": label,
                "ell_x": ell[:problem.d_x],
                "ell_w": ell[problem.d_x:problem.d_x + problem.d_w],
                "outputscale": float(os_),
            })
        except Exception:
            continue
    return BOResult(
        method=method,
        seed=seed,
        problem=problem.name,
        alpha=alpha,
        X_full=X.detach(),
        Y_full=Y.detach(),
        incumbents_x=incumbents_x_t,
        incumbent_true_cvar=incumbent_cvar_t,
        wall_seconds_per_iter=wall,
        elim_history=list(ms.get("elim_history", [])),
        theta_history=list(ms.get("theta_history", [])),
        vartheta_history=list(ms.get("vartheta_history", [])),
        theta_surv=list(ms.get("Theta_surv", [])),
        selected_expert_history=list(ms.get("selected_expert_history", [])),
        bma_weight_history=list(ms.get("bma_weight_history", [])),
        lengthscale_history=lengthscale_history,
        pool_lengthscales=pool_ls,
        incumbent_cvar_by_rule=incumbent_cvar_by_rule,
        incumbent_src_by_rule=incumbent_src_by_rule,
        refresh_log=list(ms.get("refresh_log", [])),
    )


# --- parallel dense-MC oracle scan -------------------------------------------
# The oracle CVaR is independent per design row, so the scan is embarrassingly
# parallel. For serial-sim problems (Box2D push) it is the dominant build cost
# (~n_design x n_w Box2D sims, hours single-core). We fork worker processes that
# each score a contiguous chunk of the SAME design grid; the (possibly
# unpicklable) problem instance is shared by FORK inheritance -- stashed in a
# module global before the pool starts -- so only the small chunk bounds are
# pickled per task. Analytic problems keep n_jobs=1 (no fork overhead).
_ORACLE_FORK_CTX: dict[str, Any] = {}


def _oracle_worker_init() -> None:
    torch.set_num_threads(1)  # each fork is one design-chunk; avoid thread oversubscription


def _oracle_cvar_chunk(bounds: tuple[int, int]) -> tuple[int, int, Tensor]:
    lo, hi = bounds
    ctx = _ORACLE_FORK_CTX
    cv = ctx["problem"].true_cvar(
        ctx["X_grid"][lo:hi], alpha=ctx["alpha"], n_w=ctx["n_w"])
    return lo, hi, cv.detach().cpu()


def _true_cvar_grid(problem, X_grid, alpha, n_w, n_jobs) -> Tensor:
    """Dense-MC CVaR over every row of ``X_grid``; fork-parallel when n_jobs>1."""
    n = int(X_grid.shape[0])
    if n_jobs <= 1 or n <= 1:
        return problem.true_cvar(X_grid, alpha=alpha, n_w=n_w)
    try:
        mp_ctx = mp.get_context("fork")  # inherit the problem instance, don't pickle it
    except ValueError:  # fork unavailable (non-POSIX) -> serial fallback
        return problem.true_cvar(X_grid, alpha=alpha, n_w=n_w)
    n_jobs = min(int(n_jobs), n)
    edges = torch.linspace(0, n, n_jobs + 1).round().long().tolist()
    chunks = [(edges[i], edges[i + 1]) for i in range(n_jobs)
              if edges[i] < edges[i + 1]]
    _ORACLE_FORK_CTX.update(problem=problem, X_grid=X_grid, alpha=alpha, n_w=n_w)
    out = torch.empty(n, dtype=X_grid.dtype)
    # Fork from a SINGLE-threaded parent: forking a multi-threaded process can
    # deadlock the child (a thread may hold a lock at fork time). The scan is
    # pure serial-sim work in each fork, so the parent needs no intra-op threads.
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with ProcessPoolExecutor(max_workers=len(chunks), mp_context=mp_ctx,
                                 initializer=_oracle_worker_init) as ex:
            for lo, hi, cv in ex.map(_oracle_cvar_chunk, chunks):
                out[lo:hi] = cv.to(out.dtype)
    finally:
        torch.set_num_threads(prev_threads)
        _ORACLE_FORK_CTX.clear()
    return out.to(device=X_grid.device)


def compute_oracle(
    problem: CVaRProblem,
    alpha: float,
    sobol_n_design: int | None = None,
    dense_n_w: int = 100_000,
    sobol_seed: int = 42,
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """Compute the dense-MC CVaR oracle ``x*`` and ``true_cvar_oracle``.

    ``sobol_n_design`` defaults to the problem's own ``oracle_n_design`` attribute
    (else 1024). Expensive serial-sim problems (Box2D push) set a smaller value:
    an offline probe (goal 0) showed the design-box optimum is already found
    EXACTLY at 512 Sobol designs -- 256 misses it by ~0.30 CVaR -- so push halves
    the ~4M-sim oracle scan by setting ``oracle_n_design = 512``.

    ``n_jobs`` fork-parallelises the per-design scan. Resolution order: explicit
    arg -> env ``CCVAR_ORACLE_N_JOBS`` -> problem attr ``oracle_n_jobs`` -> 1.
    Match it to the array task's CPU allocation (push sbatch requests 8).
    """
    if sobol_n_design is None:
        sobol_n_design = int(getattr(problem, "oracle_n_design", 1024))
    if n_jobs is None:
        n_jobs = int(os.environ.get(
            "CCVAR_ORACLE_N_JOBS", getattr(problem, "oracle_n_jobs", 1)))
    # Discrete-pool problems (e.g. SPEAR) expose their exact design candidates;
    # continuous problems fall back to a Sobol scan of the design box.
    if hasattr(problem, "oracle_design_grid"):
        X_grid = problem.oracle_design_grid()
    else:
        engine = SobolEngine(dimension=problem.d_x, scramble=True, seed=sobol_seed)
        u = engine.draw(sobol_n_design, dtype=problem.dtype).to(problem.device)
        lo, hi = problem.bounds_design[0], problem.bounds_design[1]
        X_grid = lo + u * (hi - lo)
    cvar_grid = _true_cvar_grid(problem, X_grid, alpha, dense_n_w, n_jobs)
    best_idx = int(torch.argmin(cvar_grid).item())
    return {
        "x_star": X_grid[best_idx].clone(),
        "true_cvar_oracle": float(cvar_grid[best_idx].item()),
        "X_grid": X_grid,
        "cvar_grid": cvar_grid,
    }
