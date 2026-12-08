"""Default per-method recommendation logic.

`posterior_cvar_recommendation` is the existing single-GP recommender from
`core/metrics.py`. Methods that use a non-`SingleTaskGP` surrogate
(e.g. the kernel ensemble) register their own recommender via `_RECOMMENDERS`.
"""
from __future__ import annotations

from collections.abc import Callable

from torch import Tensor

from ccvar_bo.core.metrics import posterior_cvar_recommendation

Recommender = Callable[..., Tensor]


def default_recommender(model, problem, alpha, **kwargs) -> Tensor:
    """Single-GP CVaR recommender (Nguyen+2021's ``find_max_in_set`` rule).

    Forwards ``train_X`` so the recommender restricts to acquired design
    points (no GP extrapolation beyond data). See
    ``posterior_cvar_recommendation`` for the rationale.
    """
    train_X = kwargs.get("train_X", None)
    return posterior_cvar_recommendation(model, problem, alpha, train_X=train_X)


def cakmak_recommender(model, problem, alpha, **kwargs) -> Tensor:
    """Cakmak+2020 recommender (``Bayesian Optimization of Risk Measures``).

    Unlike Nguyen's ``find_max_in_set`` (``default_recommender``), Cakmak reports
    the design that minimizes the posterior *mean* of the risk measure optimized
    over the **continuous** design domain -- NOT restricted to acquired points.
    This is the ``train_X=None`` branch of ``posterior_cvar_recommendation``
    (Sobol scan + L-BFGS over the design box). Scoring KG with its own paper's
    recommender instead of Nguyen's keeps the baseline faithful.
    """
    del kwargs  # KG recommends over the whole domain; the acquired-set is unused.
    return posterior_cvar_recommendation(model, problem, alpha, train_X=None)
