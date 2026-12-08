"""Monetary risk-measure utilities (right-tail / minimization convention).

The paper's headline measure is right-tail alpha-CVaR, but the whole pipeline is
written against a single scalar aggregator ``rho_alpha[f(x, W)]`` (higher = worse).
This module hosts that aggregator and lets an experiment swap CVaR for another
MONOTONE, CASH-INVARIANT measure without touching the acquisition / elimination /
recommender code -- they all call ``cvar_empirical`` (kept as the canonical name
for backward compatibility; it now dispatches on the ACTIVE risk).

Supported measures (all monotone + translation/cash-invariant, right tail):
  * ``cvar``     -- alpha-CVaR: mean of the top ceil((1-alpha)*M) losses.
  * ``var``      -- alpha-VaR: the alpha-quantile (positively homogeneous, not convex).
  * ``entropic`` -- entropic risk rho_theta(X) = (1/theta) log E[e^{theta X}]
                    (convex, not positively homogeneous). theta is a global set per
                    problem (see ``set_entropic_theta``); larger theta = more tail-averse.

The active measure is a MODULE-LEVEL setting (``set_risk``), set once per run from
the config so every call site stays parameter-free. Default is ``cvar`` so existing
behaviour / caches are byte-for-byte unchanged.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Normal

_ALPHA_CAP = 0.99

# --- active-risk selection (module-level, set once per run) -------------------
_RISKS = ("cvar", "var", "entropic")
_ACTIVE_RISK = "cvar"
_ENTROPIC_THETA = 1.0        # overwritten per-problem when risk == "entropic"


def set_risk(name: str) -> None:
    """Select the active risk measure for the whole process (one of _RISKS)."""
    global _ACTIVE_RISK
    if name not in _RISKS:
        raise ValueError(f"risk must be one of {_RISKS}, got {name!r}")
    _ACTIVE_RISK = name


def get_risk() -> str:
    return _ACTIVE_RISK


def set_entropic_theta(theta: float) -> None:
    """Set the entropic risk-aversion parameter theta (> 0)."""
    global _ENTROPIC_THETA
    if not theta > 0:
        raise ValueError(f"entropic theta must be > 0, got {theta}")
    _ENTROPIC_THETA = float(theta)


def get_entropic_theta() -> float:
    return _ENTROPIC_THETA


def calibrate_entropic_theta(sigma: float, alpha: float) -> float:
    """theta that makes entropic ~ CVaR_alpha for a Gaussian of std ``sigma``.

    Matching the two Gaussian forms  mu + (theta/2) sigma^2  ==  mu + sigma * phi(z)/(1-alpha)
    gives theta = 2 * phi(z_alpha) / ((1 - alpha) * sigma). So a unit-of-loss step is
    weighted comparably to CVaR at the problem's own scale. ``sigma`` must be > 0.
    """
    alpha = _clip_alpha(alpha)
    z = Normal(0.0, 1.0).icdf(torch.tensor(alpha)).item()
    phi = math.exp(Normal(0.0, 1.0).log_prob(torch.tensor(z)).item())
    return 2.0 * phi / ((1.0 - alpha) * max(float(sigma), 1e-12))


def _clip_alpha(alpha: float) -> float:
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    return min(alpha, _ALPHA_CAP)


# --- torch aggregators (over the trailing dimension) -------------------------
def _cvar_topk(samples: Tensor, alpha: float) -> Tensor:
    M = samples.shape[-1]
    k = max(1, math.ceil((1.0 - alpha) * M))
    return torch.topk(samples, k=k, dim=-1, largest=True).values.mean(dim=-1)


def _var_quantile(samples: Tensor, alpha: float) -> Tensor:
    # right-tail VaR = alpha-quantile of the loss (threshold, not tail mean).
    return torch.quantile(samples, alpha, dim=-1)


def _entropic(samples: Tensor) -> Tensor:
    theta = _ENTROPIC_THETA
    M = samples.shape[-1]
    return (torch.logsumexp(theta * samples, dim=-1) - math.log(M)) / theta


def cvar_empirical(samples: Tensor, alpha: float) -> Tensor:
    """Empirical right-tail risk of the ACTIVE measure over the trailing dim.

    Name kept for backward compatibility -- every acquisition / elimination /
    recommender call site routes through here, so switching ``set_risk`` switches
    them all. Returns a tensor of shape ``samples.shape[:-1]``.
    """
    alpha = _clip_alpha(alpha)
    if _ACTIVE_RISK == "cvar":
        return _cvar_topk(samples, alpha)
    if _ACTIVE_RISK == "var":
        return _var_quantile(samples, alpha)
    return _entropic(samples)


# explicit alias for new call sites that want the measure-agnostic name
risk_aggregate = cvar_empirical


def cvar_of_gaussian(mu: Tensor, sigma: Tensor, alpha: float) -> Tensor:
    """Analytic right-tail risk of a Gaussian N(mu, sigma^2), ACTIVE measure.

    cvar: mu + sigma phi(Phi^{-1}(a))/(1-a);  var: mu + sigma Phi^{-1}(a);
    entropic: mu + (theta/2) sigma^2.
    """
    alpha = _clip_alpha(alpha)
    sigma = sigma.clamp_min(1e-12)
    if _ACTIVE_RISK == "entropic":
        return mu + 0.5 * _ENTROPIC_THETA * sigma.pow(2)
    standard = Normal(torch.zeros_like(mu), torch.ones_like(mu))
    z_alpha = standard.icdf(torch.full_like(mu, alpha))
    if _ACTIVE_RISK == "var":
        return mu + sigma * z_alpha
    pdf_z = torch.exp(standard.log_prob(z_alpha))
    return mu + sigma * pdf_z / (1.0 - alpha)


# --- numpy aggregator (for problems whose true_cvar is written in numpy) -----
def risk_aggregate_np(values: np.ndarray, alpha: float) -> float:
    """ACTIVE-measure risk of a 1-D numpy array of losses (right tail)."""
    alpha = _clip_alpha(alpha)
    v = np.asarray(values, dtype=np.float64).ravel()
    m = v.shape[0]
    if _ACTIVE_RISK == "cvar":
        k = max(1, int(np.ceil((1.0 - alpha) * m)))
        return float(np.partition(v, m - k)[m - k:].mean())
    if _ACTIVE_RISK == "var":
        # match torch.quantile (linear interpolation) so metric == acquisition scale
        return float(np.quantile(v, alpha))
    theta = _ENTROPIC_THETA
    a = float(np.max(theta * v))                       # stable logsumexp
    lse = a + math.log(float(np.exp(theta * v - a).sum()))
    return float((lse - math.log(m)) / theta)
