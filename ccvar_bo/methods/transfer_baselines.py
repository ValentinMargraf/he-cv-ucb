"""Transfer-AWARE baselines over the SAME expert pool as ``transfer_ucb``.

These isolate the credal-pool-plus-medoid contribution from mere access to the
source pool. ``rho_ucb_mle`` / ``rho_ucb_map`` / ``rho_ts_mle`` fit a GP from
scratch on the target data and never see the sources, so a win over them could be
"transfer has information" rather than "our credal treatment of it is good". The
baselines here get the identical frozen-expert pool and collapse it the STANDARD
ways:

  * ``transfer_select_{ucb,ts,kg}`` -- HARD model selection: pick the single
    frozen expert with the highest marginal log-likelihood (log-evidence) on the
    current target data, then run the corresponding Nguyen/Cakmak acquisition with
    that one GP. The transfer analog of MLE: evidence is bulk-dominated, so this is
    expected to pick the smoothest expert and mis-rank the CVaR tail.
  * ``transfer_bma_ucb`` -- SOFT model averaging (RGPE-lite): softmax(log-evidence)
    weights over the experts, CV-UCB on the moment-matched Gaussian-mixture
    posterior. The harder foil: if BMA keeps enough weight on the tail-resolving
    expert it may tie ``transfer_ucb``, in which case credal pessimism ~= soft
    weighting here and the CVaR-specific argument becomes the only differentiator.

All four reuse ``problem.expert_thetas`` (the transfer pool) -- no new problem
code. Each proposer/recommender ignores the loop-fitted ``model`` and rebuilds the
selected/averaged surrogate from the pool, exactly as ``transfer_ucb`` does.
"""
from __future__ import annotations

import inspect
from typing import Any

import torch
from torch import Tensor

from ccvar_bo.baselines.rho_kg_apx import propose_rho_kg_apx
from ccvar_bo.baselines.rho_ts import propose_rho_ts
from ccvar_bo.baselines.rho_ucb import propose_rho_ucb
from ccvar_bo.core.metrics import posterior_cvar_recommendation
from ccvar_bo.core.misspec_gp import fit_fixed_full_gp


# --- pool + evidence --------------------------------------------------------
def _experts(problem):
    experts = getattr(problem, "expert_thetas", None)
    if not experts:
        raise ValueError(
            "transfer baselines require a non-empty problem.expert_thetas "
            f"(one ExpertTheta per source task); {type(problem).__name__} exposes "
            f"{experts!r}."
        )
    return experts


def _fit_expert(problem, th, X: Tensor, Y: Tensor):
    return fit_fixed_full_gp(
        X, Y, problem.bounds_joint,
        ell=th.ls, outputscale=th.outputscale, noise=th.noise, kernel=th.kernel,
    )


def _log_evidence(model) -> float:
    """Exact GP log marginal likelihood log p(y | X, theta) in the model's
    standardized-output space. PURE evidence (no hyperparameter prior term), so it
    is the faithful model-selection / BMA-weighting quantity. All experts share the
    same Normalize/Standardize (fit on the same target Y), so cross-expert values
    are directly comparable. Returns -inf on a numerical failure so a broken expert
    is never selected."""
    was_training = model.training
    try:
        model.train()
        with torch.no_grad():
            mvn = model.likelihood(model(*model.train_inputs))
            y = model.train_targets
            ll = mvn.log_prob(y.reshape(mvn.mean.shape))
        return float(ll.sum().item())
    except Exception:
        return float("-inf")
    finally:
        model.eval() if not was_training else model.train()


def _fit_pool(problem, X: Tensor, Y: Tensor) -> tuple[list, list[float]]:
    """Fit every frozen expert on the target data; return (models, log-evidences)."""
    models, les = [], []
    for th in _experts(problem):
        m = _fit_expert(problem, th, X, Y)
        models.append(m)
        les.append(_log_evidence(m))
    return models, les


def _best_expert(problem, X: Tensor, Y: Tensor):
    """The single frozen expert with the highest log-evidence on the target data."""
    models, les = _fit_pool(problem, X, Y)
    return models[int(torch.tensor(les).argmax())]


def _best_expert_named(problem, X: Tensor, Y: Tensor):
    """(model, name) of the single highest-log-evidence expert -- the tracked
    variant of ``_best_expert`` so the proposer can log WHICH expert it selected."""
    models, les = _fit_pool(problem, X, Y)
    idx = int(torch.tensor(les).argmax())
    return models[idx], _experts(problem)[idx].name


def _log_selected(state, name: str):
    """Append the per-iter selected-expert name to the method state (created lazily).

    Threaded through the loop's ``method_state`` mechanism (see ``_call_proposer``);
    the runner reads ``state['selected_expert_history']`` into the result JSON so the
    post-mortem can show whether HARD selection locks onto an oversmoother."""
    if state is None:
        state = {}
    state.setdefault("selected_expert_history", []).append(name)
    return state


def _fwd(fn, kwargs: dict) -> dict:
    """Forward only the kwargs ``fn`` explicitly accepts (acqf budget knobs)."""
    params = inspect.signature(fn).parameters
    return {k: v for k, v in kwargs.items() if k in params}


# --- BMA mixture surrogate --------------------------------------------------
class _MixPosterior:
    def __init__(self, mean: Tensor, variance: Tensor) -> None:
        self.mean = mean
        self.variance = variance


class _WeightedMixtureGP:
    """softmax(log-evidence)-weighted Gaussian mixture over the frozen experts.
    ``posterior(X)`` returns the moment-matched Gaussian: mean = sum_k w_k mu_k,
    var = sum_k w_k (var_k + mu_k^2) - mean^2 (within-expert + between-expert
    disagreement). Duck-types ``model.posterior`` so it drops into the CV-UCB
    acquisition and the posterior-CVaR recommender unchanged."""

    def __init__(self, models: list, weights: Tensor) -> None:
        self.models = models
        self.weights = weights          # (K,) sums to 1

    def posterior(self, X: Tensor):
        means, varis = [], []
        for m in self.models:
            p = m.posterior(X)
            means.append(p.mean)
            varis.append(p.variance.clamp_min(1e-12))
        M = torch.stack(means, dim=0)                     # (K, ...)
        V = torch.stack(varis, dim=0)
        w = self.weights.to(M).reshape(-1, *([1] * (M.dim() - 1)))
        mix_mean = (w * M).sum(dim=0)
        mix_var = (w * (V + M ** 2)).sum(dim=0) - mix_mean ** 2
        return _MixPosterior(mix_mean, mix_var.clamp_min(1e-12))


def _bma_model(problem, X: Tensor, Y: Tensor) -> _WeightedMixtureGP:
    models, les = _fit_pool(problem, X, Y)
    le = torch.tensor(les, dtype=torch.double)
    le = torch.where(torch.isfinite(le), le, torch.full_like(le, -1e18))
    weights = torch.softmax(le - le.max(), dim=0)         # evidence-weighted BMA
    return _WeightedMixtureGP(models, weights)


# --- HARD selection: CV-UCB / CV-TS / KG on the best-evidence expert --------
def propose_transfer_select_ucb(model, problem, train_X, train_Y, alpha, state=None, **kwargs):  # noqa: ARG001
    m, name = _best_expert_named(problem, train_X, train_Y)
    x = propose_rho_ucb(m, problem, train_X, train_Y, alpha, **_fwd(propose_rho_ucb, kwargs))
    return x, _log_selected(state, name)


def propose_transfer_select_ts(model, problem, train_X, train_Y, alpha, state=None, **kwargs):  # noqa: ARG001
    m, name = _best_expert_named(problem, train_X, train_Y)
    x = propose_rho_ts(m, problem, train_X, train_Y, alpha, **_fwd(propose_rho_ts, kwargs))
    return x, _log_selected(state, name)


def propose_transfer_select_kg(model, problem, train_X, train_Y, alpha, state=None, **kwargs):  # noqa: ARG001
    m, name = _best_expert_named(problem, train_X, train_Y)
    x = propose_rho_kg_apx(m, problem, train_X, train_Y, alpha)
    return x, _log_selected(state, name)


def recommend_transfer_select(model, problem, alpha, **kwargs):  # noqa: ARG001
    """Nguyen find_max_in_set on the best-evidence expert (UCB/TS)."""
    train_X, train_Y = kwargs["train_X"], kwargs["train_Y"]
    m = _best_expert(problem, train_X, train_Y)
    return posterior_cvar_recommendation(m, problem, alpha, train_X=train_X)


def recommend_transfer_select_kg(model, problem, alpha, **kwargs):  # noqa: ARG001
    """Cakmak continuous recommender on the best-evidence expert (matches the KG
    baseline's own recommender)."""
    train_X, train_Y = kwargs["train_X"], kwargs["train_Y"]
    m = _best_expert(problem, train_X, train_Y)
    return posterior_cvar_recommendation(m, problem, alpha, train_X=None)


# --- SOFT averaging: CV-UCB on the evidence-weighted mixture -----------------
def propose_transfer_bma_ucb(model, problem, train_X, train_Y, alpha, state=None, **kwargs):  # noqa: ARG001
    mix = _bma_model(problem, train_X, train_Y)
    x = propose_rho_ucb(mix, problem, train_X, train_Y, alpha, **_fwd(propose_rho_ucb, kwargs))
    # Log the per-iter BMA weight vector {expert_name: w_k} so the post-mortem can
    # see whether soft averaging keeps mass on the tail-resolving expert or dilutes
    # it across the oversmoothers (the danger-tie with transfer_ucb).
    names = [th.name for th in _experts(problem)]
    if state is None:
        state = {}
    state.setdefault("bma_weight_history", []).append(
        {n: round(float(w), 5) for n, w in zip(names, mix.weights)})
    return x, state


def recommend_transfer_bma(model, problem, alpha, **kwargs):  # noqa: ARG001
    train_X, train_Y = kwargs["train_X"], kwargs["train_Y"]
    mix = _bma_model(problem, train_X, train_Y)
    return posterior_cvar_recommendation(mix, problem, alpha, train_X=train_X)
