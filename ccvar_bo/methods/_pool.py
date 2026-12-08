"""Candidate-pool core of HE-CV-UCB (Algorithm 1).

One GP per candidate theta in the finite set Theta. Each iteration:
  1. fold in the last observation and eliminate candidates whose accumulated
     residuals exceed sqrt(xi * n) + beta * sum(sigma) (two-sided);
  2. doubly-optimistic (x_t, theta_t) = argmin_{x, theta} CVaR[mu - beta sigma];
  3. pessimistic vartheta_t = argmax_theta CVaR[mu + beta sigma] at x_t;
  4. lacing w_t = argmax_w [u^vartheta(x_t, w) - l^theta(x_t, w)].
The recommender returns a queried design that is robust across the survivors.
This codebase MINIMIZES right-tail CVaR.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Hashable

import torch
from botorch.optim.optimize import optimize_acqf
from torch import Tensor

from ccvar_bo.core.cvar import cvar_empirical
from ccvar_bo.core.misspec_gp import fit_fixed_full_gp

Fitter = Callable[[Tensor, Tensor, Tensor], object]


PoolEntry = tuple[Hashable, Fitter]


BETA_DEFAULT: float = 3.0


XI_DEFAULT: float = 0.5   # theory-faithful (xi_t~0.28 for sigma_eps~0.1; see Thm-4 schedule


ACQF_NUM_RESTARTS: int = 5


ACQF_RAW_SAMPLES: int = 128


DELTA_DEFAULT: float = 0.1


def _fresh_state(pool: list[PoolEntry]) -> dict[str, Any]:
    member_ids = [m_id for m_id, _ in pool]
    fitters_map: dict[Hashable, Fitter] = {m_id: fitter for m_id, fitter in pool}
    return {
        # NB: ``Theta_surv`` is preserved for backward-compat with existing tests
        # and external code. For the lengthscale pool it IS a list of surviving
        # lengthscales; for the kernel pool it's a list of (kernel, mode) string ids.
        "Theta_surv":       list(member_ids),
        "theta_history":    [],
        "vartheta_history": [],
        # Elimination event log: one {"iter", "member", "side"} dict per pruned
        # member, recorded at the iteration the criterion fired. ``iter`` is the
        # number of observed BO queries folded in at elimination time.
        "elim_history":     [],
        # Residual arrays: eta_resid[m] contains the upper-side residuals from
        # iterations where m was chosen as the OPTIMISTIC surrogate theta_t;
        # sigma_upper[m] the matching posterior sigmas at (x_i, w_i).
        # etahat_resid / sigma_lower analogously for m chosen as PESSIMISTIC
        # ``vartheta_t``. Names kept as ``upper``/``lower`` to match the spec.
        "eta_resid":        {m_id: [] for m_id in member_ids},
        "etahat_resid":     {m_id: [] for m_id in member_ids},
        "sigma_upper":      {m_id: [] for m_id in member_ids},
        "sigma_lower":      {m_id: [] for m_id in member_ids},
        "_pending_query":   None,
        "_fitters":         fitters_map,
    }


def _per_atom_mu_sigma(
    model,
    x_design: Tensor,
    W_atoms: Tensor,
) -> tuple[Tensor, Tensor]:
    """Analytic per-atom posterior mean and std at the cartesian product (x_i, w_j).

    Returns mu, sigma both of shape ``(n_x, M)``.
    """
    n_x = x_design.shape[0]
    M = W_atoms.shape[0]
    d_x = x_design.shape[-1]
    d_w = W_atoms.shape[-1]
    x_rep = x_design.unsqueeze(1).expand(n_x, M, d_x)
    w_rep = W_atoms.unsqueeze(0).expand(n_x, M, d_w)
    # Keep the candidate BATCH dim (n_x, M, d): botorch then builds block-diagonal
    # per-candidate (M, M) covariances instead of one (n_x*M)^2 joint covariance
    # -- same marginal mu/sigma, but O(n_x * M^2) memory not O((n_x*M)^2). Flattening
    # here OOMs at d=10 joint (n_x=raw_samples x M=m_atoms -> multi-GB covariance).
    joint = torch.cat([x_rep, w_rep], dim=-1)
    post = model.posterior(joint)
    mu = post.mean.reshape(n_x, M)
    sigma = post.variance.clamp_min(1e-12).sqrt().reshape(n_x, M)
    return mu, sigma


def _c_l_from_atoms(mu: Tensor, sigma: Tensor, beta: float, alpha: float) -> Tensor:
    """LCB on the ACTIVE right-tail risk (min convention) of (mu - beta*sigma).

    Routes through ``cvar_empirical`` so the band -- and hence the doubly-optimistic
    selection and legacy elimination built on it -- use whichever monotone risk
    measure is active (CVaR / VaR / entropic)."""
    return cvar_empirical(mu - beta * sigma, alpha)


def _c_u_from_atoms(mu: Tensor, sigma: Tensor, beta: float, alpha: float) -> Tensor:
    """UCB on the ACTIVE right-tail risk (min convention) of (mu + beta*sigma)."""
    return cvar_empirical(mu + beta * sigma, alpha)


def _optimize_c_l_for_member(
    model, problem, alpha: float, beta: float,
) -> tuple[Tensor, float]:
    """Step 2 of the algorithm (per-member): argmin_x c_l^theta(x; alpha).

    Returns (x_best, c_l_at_x_best) for this single surrogate. The outer loop
    in ``_propose_with_pool`` then takes the member with the minimum c_l_at_x_best
    across surviving members, giving the joint argmin over (x, theta).
    """
    d_x = problem.d_x
    W_atoms = problem.W_atoms

    class _NegCLMin(torch.nn.Module):
        """``optimize_acqf`` MAXIMIZES; we want argmin c_l, so return -c_l."""

        def __init__(self) -> None:
            super().__init__()
            self.X_pending = None

        def set_X_pending(self, X_pending) -> None:  # noqa: D401
            self.X_pending = X_pending

        def forward(self, X: Tensor) -> Tensor:
            x = X.view(X.shape[0], d_x)
            mu, sigma = _per_atom_mu_sigma(model, x, W_atoms)
            return -_c_l_from_atoms(mu, sigma, beta, alpha)

    cand, val = optimize_acqf(
        acq_function=_NegCLMin(),
        bounds=problem.bounds_design,
        q=1,
        num_restarts=ACQF_NUM_RESTARTS,
        raw_samples=ACQF_RAW_SAMPLES,
        options={"batch_limit": 1, "maxiter": 200},
    )
    return cand.view(1, d_x), float(-val.item())


def _evaluate_c_u_at(model, x_design: Tensor, problem, alpha: float, beta: float) -> float:
    """Step 3 of the algorithm (per-member): c_u^theta(x_t; alpha) at a single x.

    The outer loop in ``_propose_with_pool`` then takes the member with the
    MAXIMUM of this across surviving members, giving vartheta_t.
    """
    with torch.no_grad():
        mu, sigma = _per_atom_mu_sigma(model, x_design, problem.W_atoms)
        c_u = _c_u_from_atoms(mu, sigma, beta, alpha)
    return float(c_u.item())


def _optimize_lacing_w(
    model_theta_opt, model_vartheta_pess, x_t: Tensor, problem, beta: float,
) -> Tensor:
    """Step 4 of the algorithm: argmax_w [u^{vartheta_t}(x_t, w) - l^{theta_t}(x_t, w)].

    The pessimistic surrogate's pointwise UCB minus the optimistic surrogate's
    pointwise LCB. Maximised over the env bounds via ``optimize_acqf``.
    Returns w_t of shape ``(1, d_w)``.
    """
    d_x = problem.d_x
    d_w = problem.d_w

    class _LacingGap(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.X_pending = None

        def set_X_pending(self, X_pending) -> None:  # noqa: D401
            self.X_pending = X_pending

        def forward(self, X: Tensor) -> Tensor:
            # X: (b, q, d_w) with q=1. Build joint (x_t, w) per row.
            b = X.shape[0]
            w = X.view(b, d_w)
            x_rep = x_t.expand(b, d_x)
            joint = torch.cat([x_rep, w], dim=-1)
            p_opt = model_theta_opt.posterior(joint)
            p_pess = model_vartheta_pess.posterior(joint)
            mu_opt = p_opt.mean.view(b)
            std_opt = p_opt.variance.clamp_min(1e-12).sqrt().view(b)
            mu_pess = p_pess.mean.view(b)
            std_pess = p_pess.variance.clamp_min(1e-12).sqrt().view(b)
            l_opt = mu_opt - beta * std_opt   # l^{theta_t}(x_t, w)
            u_pess = mu_pess + beta * std_pess  # u^{vartheta_t}(x_t, w)
            return u_pess - l_opt

    cand, _ = optimize_acqf(
        acq_function=_LacingGap(),
        bounds=problem.bounds_env,
        q=1,
        num_restarts=ACQF_NUM_RESTARTS,
        raw_samples=ACQF_RAW_SAMPLES,
        options={"batch_limit": 1, "maxiter": 200},
    )
    return cand.view(1, d_w)


def _maybe_eliminate(
    state, member_id: Hashable, *, side: str, xi: float, beta: float, iteration: int
) -> None:
    """Apply the side-stratified elimination criterion to ``member_id``.

    ``side='upper'`` uses ``eta_resid + sigma_upper`` (the residuals from
    iterations where this member was theta_t); ``side='lower'`` uses
    ``etahat_resid + sigma_lower`` (vartheta_t residuals).
    Keeps at least one survivor (safety net). On elimination, appends an event
    ``{"iter": iteration, "member": member_id, "side": side}`` to
    ``state["elim_history"]``.
    """
    if member_id not in state["Theta_surv"]:
        return
    if member_id in state.get("_protected", ()):  # anchor never eliminated (rf variant)
        return
    if len(state["Theta_surv"]) <= 1:
        return    # safety net
    if side == "upper":
        resids = state["eta_resid"][member_id]
        sigmas = state["sigma_upper"][member_id]
    else:
        resids = state["etahat_resid"][member_id]
        sigmas = state["sigma_lower"][member_id]
    n = len(resids)
    if n == 0:
        return
    lhs = abs(sum(resids))
    rhs = math.sqrt(xi * n) + beta * sum(sigmas)
    if lhs > rhs:
        state["Theta_surv"].remove(member_id)
        state["elim_history"].append(
            {"iter": iteration, "member": member_id, "side": side}
        )


def _propose_with_pool(
    pool: list[PoolEntry],
    problem,
    train_X: Tensor,
    train_Y: Tensor,
    alpha: float,
    state: dict[str, Any] | None,
    beta: float,
    xi: float,
    sigma_eps: float | None = None,
    delta: float = DELTA_DEFAULT,
) -> tuple[Tensor, dict[str, Any]]:
    """Algorithm 1's per-iteration body. ``pool`` is used only on cold start.

    If ``sigma_eps`` is given, the elimination noise budget uses the theory
    schedule ``xi_t = 2 sigma_eps^2 log(2|Theta| pi^2 t^2 / (3 delta))`` (paper
    Thm 4) instead of the constant ``xi``.

    """
    _step2 = _optimize_c_l_for_member
    if state is None:
        state = _fresh_state(pool)

    # Fold the previous iteration's pending observation into the residual arrays.
    # The loop appended (x_t, w_t, y_t); train_Y[-1] is y_t. ``_pending_query``
    # holds the pre-observation mu/sigma from the chosen surrogates.
    if state.get("_pending_query") is not None:
        pq = state["_pending_query"]
        y_t = float(train_Y[-1].item())
        # Standardize residuals/sigmas by the output scale so the constant-xi noise
        # budget is calibrated independent of the problem's output magnitude.
        scale = pq.get("out_scale", 1.0) or 1.0
        eta = (y_t - pq["mu_theta"]) / scale
        etahat = (y_t - pq["mu_vartheta"]) / scale
        state["eta_resid"][pq["theta_t"]].append(eta)
        state["sigma_upper"][pq["theta_t"]].append(pq["sigma_theta"] / scale)
        state["etahat_resid"][pq["vartheta_t"]].append(etahat)
        state["sigma_lower"][pq["vartheta_t"]].append(pq["sigma_vartheta"] / scale)
        # Iteration = number of observed BO queries folded so far (= count of
        # completed proposer steps, since theta_history is appended once/step).
        t_elim = len(state["theta_history"])
        if sigma_eps is not None:
            # Theory schedule: |Theta| is the original pool size (eta_resid keys
            # are never removed); evaluate at the current iteration t_elim>=1.
            n_theta = len(state["eta_resid"])
            xi_eff = (
                2.0 * sigma_eps ** 2
                * math.log(2.0 * n_theta * math.pi ** 2 * max(t_elim, 1) ** 2 / (3.0 * delta))
            )
        else:
            xi_eff = xi
        _maybe_eliminate(state, pq["theta_t"], side="upper", xi=xi_eff, beta=beta, iteration=t_elim)
        if pq["vartheta_t"] != pq["theta_t"]:
            _maybe_eliminate(state, pq["vartheta_t"], side="lower", xi=xi_eff, beta=beta, iteration=t_elim)
        state["_pending_query"] = None

    # Step 1: refit one GP per surviving pool member on the full history.
    # Fully-fit members (the kernel/prior pool's MLL/MAP fitters) occasionally fail
    # to converge (fit_gpytorch_mll ModelFittingError); fall back to a robust
    # non-optimized GP so one bad fit doesn't abort the whole BO run. Fixed-pool
    # members never hit this path. The fallback is logged via state["fit_fallbacks"].
    fitters = state["_fitters"]
    models: dict[Hashable, object] = {}
    for member_id in state["Theta_surv"]:
        try:
            models[member_id] = fitters[member_id](
                train_X, train_Y, problem.bounds_joint,
            )
        except Exception:
            dd = train_X.shape[-1]
            models[member_id] = fit_fixed_full_gp(
                train_X, train_Y, problem.bounds_joint,
                ell=[0.3] * dd, outputscale=1.0, noise=1e-2,
            )
            state.setdefault("fit_fallbacks", []).append((member_id, len(train_Y)))

    # Step 2: doubly-optimistic (x_t, theta_t) = argmin over (x, theta) of c_l^theta(x).
    best_theta: Hashable | None = None
    best_x: Tensor | None = None
    best_cl = float("inf")
    for member_id in state["Theta_surv"]:
        x_theta, cl_at_x = _step2(models[member_id], problem, alpha, beta)
        if cl_at_x < best_cl:
            best_cl = cl_at_x
            best_theta = member_id
            best_x = x_theta
    theta_t = best_theta
    x_t = best_x       # shape (1, d_x)

    # Step 3: pessimistic vartheta_t = argmax over surviving theta of c_u^theta(x_t).
    best_var_theta: Hashable | None = None
    best_cu = float("-inf")
    for member_id in state["Theta_surv"]:
        cu = _evaluate_c_u_at(models[member_id], x_t, problem, alpha, beta)
        if cu > best_cu:
            best_cu = cu
            best_var_theta = member_id
    vartheta_t = best_var_theta

    # Step 4: lacing w_t.
    w_t = _optimize_lacing_w(
        models[theta_t], models[vartheta_t], x_t, problem, beta,
    )

    state["theta_history"].append(theta_t)
    state["vartheta_history"].append(vartheta_t)

    # Record the pre-observation predictions for the residual update next iteration.
    joint = torch.cat([x_t.view(problem.d_x), w_t.view(problem.d_w)], dim=-1).view(1, problem.d)
    with torch.no_grad():
        p_t = models[theta_t].posterior(joint)
        p_v = models[vartheta_t].posterior(joint)
        mu_t = float(p_t.mean.view(-1)[0].item())
        sigma_t = float(p_t.variance.view(-1)[0].clamp_min(1e-12).sqrt().item())
        mu_v = float(p_v.mean.view(-1)[0].item())
        sigma_v = float(p_v.variance.view(-1)[0].clamp_min(1e-12).sqrt().item())
        # Posterior mu/sigma come back in RAW output units (botorch un-standardizes),
        # so residuals and sigmas inherit the problem's magnitude. The elimination
        # noise budget sqrt(xi*n) uses a constant xi that is only meaningful in
        # STANDARDIZED units; record the Standardize stdv so the fold-in below can
        # divide residuals/sigmas by it and keep the criterion scale-invariant
        # (otherwise xi is negligible on large-magnitude problems e.g. microgrid
        # ~1e5, causing premature noise-driven eliminations on n=1).
        ot = getattr(models[theta_t], "outcome_transform", None)
        out_scale = 1.0
        if ot is not None and getattr(ot, "stdvs", None) is not None:
            out_scale = float(ot.stdvs.view(-1)[0].item())
        if not out_scale > 0:
            out_scale = 1.0

    state["_pending_query"] = {
        "joint": joint.detach(),
        "mu_theta": mu_t, "sigma_theta": sigma_t,
        "mu_vartheta": mu_v, "sigma_vartheta": sigma_v,
        "out_scale": out_scale,
        "theta_t": theta_t, "vartheta_t": vartheta_t,
    }
    return joint, state


def _recommend_with_pool(
    pool: list[PoolEntry],
    problem,
    alpha: float,
    train_X: Tensor,
    train_Y: Tensor,
    state: dict[str, Any] | None,
    rule: str = "pessimistic",
) -> Tensor:
    """Recommend ``x_hat`` pessimistically over the surviving credal set.

    Generalizes Nguyen's ``find_max_in_set`` (argmin over acquired x of the
    plug-in posterior-mean CVaR for the *single* model) to the surviving *pool*:

        x_hat = argmin_x  max_{theta in surv}  CVaR_alpha[ mu^theta(x, W) ]

    over the acquired DESIGN points. Because the well-specified model is never
    eliminated (theta* in surv), the max-over-survivors is a per-x upper bound on
    the true CVaR, so minimizing it controls true regret -- and a well-specified
    survivor vetoes any x that some misspecified survivor wrongly likes. This
    deliberately uses **no likelihood-based model selection** (the elimination /
    credal framing exists precisely to avoid trusting a single MLE/MLL-picked
    model); the only pessimism is the credal max over the surviving set, with the
    per-model statistic being the posterior MEAN CVaR (matching Nguyen) rather
    than the uncertainty-inflated upper band ``c_u``.

    Restricting to acquired points avoids the GP's boundary-extrapolation
    pathology that infects continuous-domain recommenders (see the
    diagnose-recommender note in core/metrics.py).
    """
    if state is not None and state.get("Theta_surv"):
        surv = list(state["Theta_surv"])
        fitters = state["_fitters"]
    else:
        surv = [m_id for m_id, _ in pool]
        fitters = dict(pool)

    d_x = problem.d_x
    W_atoms = problem.W_atoms

    # Restrict to acquired design points.
    X_design = train_X[:, :d_x].to(dtype=problem.dtype, device=problem.device)

    rows: list[Tensor] = []
    for member_id in surv:
        try:
            m = fitters[member_id](train_X, train_Y, problem.bounds_joint)
        except Exception:
            dd = train_X.shape[-1]
            m = fit_fixed_full_gp(
                train_X, train_Y, problem.bounds_joint,
                ell=[0.3] * dd, outputscale=1.0, noise=1e-2,
            )
        with torch.no_grad():
            mu_per_atom, _ = _per_atom_mu_sigma(m, X_design, W_atoms)
            rows.append(cvar_empirical(mu_per_atom, alpha))    # CVaR_alpha[mu^theta] per acquired x
    C = torch.stack(rows)                                       # (n_surv, n_x)

    # Aggregate the per-member CVaR over the credal set into one ranking of x.
    # 'pessimistic' (Gamma-maximin) is the original rule but drifts with a diverse
    # unpruned set; 'medoid' (the paper's decision-level rule) and 'mean' are
    # robust to a single mispredicting member (see _mc_recommender_probe).
    if rule == "pessimistic":
        best = int(C.max(0).values.argmin())
    elif rule == "mean":
        best = int(C.mean(0).argmin())
    elif rule == "median":
        best = int(C.median(0).values.argmin())
    elif rule == "medoid":
        member_best = [int(C[i].argmin()) for i in range(C.shape[0])]   # each model's x*
        pts = X_design[member_best]
        best = member_best[int(torch.cdist(pts, pts).sum(1).argmin())]
    else:
        raise ValueError(f"unknown recommender rule {rule!r}")
    return X_design[best].view(d_x)


def _recommend_with_pool_all_rules(
    pool: list[PoolEntry],
    problem,
    alpha: float,
    train_X: Tensor,
    train_Y: Tensor,
    state: dict[str, Any] | None,
    beta: float = BETA_DEFAULT,
) -> dict[str, Tensor]:
    """Score EVERY recommender rule from a SINGLE fit of the surviving pool.

    The recommendation is a pure return step -- it never changes which points were
    queried -- so every rule is scorable from the same run/trajectory. Returns
    ``{rule: x_hat}`` for:
      * ``medoid``           -- the paper's decision-level rule (current default),
      * ``mean`` / ``median``-- central per-member CVaR,
      * ``pessimistic``      -- argmin_x max_theta CVaR[mu^theta] (Gamma-maximin),
      * ``pessimistic_band`` -- argmin_x max_theta c_u^theta (the paper's robust
                                return rule, Alg. 1 line 15, on the UPPER band).
    The loop logs each rule's regret so the best return strategy is an empirical
    finding rather than an assertion. Members are fit once; the two aggregates
    (mean-CVaR ``C`` and upper-band-CVaR ``Cu``) reuse that single fit.
    """
    if state is not None and state.get("Theta_surv"):
        surv = list(state["Theta_surv"])
        fitters = state["_fitters"]
    else:
        surv = [m_id for m_id, _ in pool]
        fitters = dict(pool)

    d_x = problem.d_x
    X_design = train_X[:, :d_x].to(dtype=problem.dtype, device=problem.device)
    coef = float(beta)                     # raw-beta band coefficient

    rows_mean: list[Tensor] = []
    rows_cu: list[Tensor] = []
    for member_id in surv:
        try:
            m = fitters[member_id](train_X, train_Y, problem.bounds_joint)
        except Exception:
            dd = train_X.shape[-1]
            m = fit_fixed_full_gp(
                train_X, train_Y, problem.bounds_joint,
                ell=[0.3] * dd, outputscale=1.0, noise=1e-2,
            )
        with torch.no_grad():
            mu_per_atom, sig_per_atom = _per_atom_mu_sigma(m, X_design, problem.W_atoms)
            rows_mean.append(cvar_empirical(mu_per_atom, alpha))
            rows_cu.append(cvar_empirical(mu_per_atom + coef * sig_per_atom, alpha))
    C = torch.stack(rows_mean)        # (n_surv, n_x)  per-member mean-CVaR
    Cu = torch.stack(rows_cu)         # (n_surv, n_x)  per-member upper-band CVaR

    member_best = [int(C[i].argmin()) for i in range(C.shape[0])]   # each model's x*
    pts = X_design[member_best]
    central_pos = int(torch.cdist(pts, pts).sum(1).argmin())        # most-central member
    medoid_idx = member_best[central_pos]

    # Borda rank-aggregation over acquired designs. Each member ranks the designs
    # by ascending mean-CVaR (rank 0 = that member's best); the Borda winner
    # minimises the TOTAL rank across members (equivalently, maximises the Borda
    # score). Uses ORDERINGS only, so it is invariant to per-member monotone CVaR
    # miscalibration -- the rank-consensus counterpart of ``pessimistic`` (which
    # aggregates the SAME per-member mean-CVaR by worst-case instead of by rank).
    # argsort-of-argsort turns values into per-member rank positions.
    ranks = C.argsort(dim=1).argsort(dim=1)          # (n_surv, n_x) rank per member
    borda_idx = int(ranks.sum(dim=0).argmin())       # lowest total rank = most preferred

    mean_idx = int(C.mean(0).argmin())
    median_idx = int(C.median(0).values.argmin())
    pess_idx = int(C.max(0).values.argmin())
    band_idx = int(Cu.max(0).values.argmin())

    x_by_rule = {
        "medoid":           X_design[medoid_idx].view(d_x),
        "mean":             X_design[mean_idx].view(d_x),
        "median":           X_design[median_idx].view(d_x),
        "pessimistic":      X_design[pess_idx].view(d_x),
        "pessimistic_band": X_design[band_idx].view(d_x),
        "borda":            X_design[borda_idx].view(d_x),
    }
    # Provenance: the pool member each rule's recommendation is attributable to.
    #   medoid            -> the selected (most-central) member;
    #   pessimistic/_band -> the BINDING worst-case member (argmax_theta at x_hat)
    #                        -- "which model made us cautious HERE";
    #   mean/median/borda -> the CHAMPION (argmin-CVaR member at x_hat), a proxy
    #                        since these are consensus rules with no single driver.
    # Lets us read off whether the winning recommendation traces to the minority
    # short-ell_w tail-resolving member (the credal-set mechanism) or the smoothers.
    src_by_rule = {
        "medoid":           surv[central_pos],
        "mean":             surv[int(C[:, mean_idx].argmin())],
        "median":           surv[int(C[:, median_idx].argmin())],
        "pessimistic":      surv[int(C[:, pess_idx].argmax())],
        "pessimistic_band": surv[int(Cu[:, band_idx].argmax())],
        "borda":            surv[int(C[:, borda_idx].argmin())],
    }
    return x_by_rule, src_by_rule


TRACKED_RULES: tuple[str, ...] = ("medoid", "pessimistic", "borda")
