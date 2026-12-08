"""Unified proposer/recommender dispatch: try ccvar_bo.methods first,
fall back to ccvar_bo.baselines. Used by core/loop.py."""
from __future__ import annotations

from collections.abc import Callable

from ccvar_bo import baselines as _baselines
from ccvar_bo import methods as _methods


def get_proposer(name: str) -> Callable:
    try:
        return _methods.get_proposer(name)
    except KeyError:
        pass
    try:
        return _baselines.get_proposer(name)
    except KeyError as e:
        raise KeyError(f"Unknown method {name!r}") from e


def get_recommender(name: str) -> Callable:
    try:
        return _methods.get_recommender(name)
    except KeyError:
        pass
    try:
        return _baselines.get_recommender(name)
    except KeyError as e:
        raise KeyError(f"Unknown method {name!r}") from e


def get_multi_recommender(name: str):
    """Return a ``{rule: x_hat}`` multi-recommender for ``name``, or ``None``.

    Only the pool methods (rra_ucb_fp_mat_tied, rra_ucb_mc_saas) register one;
    everything else returns ``None`` and the loop logs a single recommender."""
    getter = getattr(_methods, "get_multi_recommender", None)
    return getter(name) if getter is not None else None
