"""Baselines: CV-UCB, CV-TS (Nguyen et al. 2021), rho-KG^apx (Cakmak et al. 2020), random search.

``rho_ucb_mle`` / ``rho_ts_mle`` / ``rho_kg`` are the from-scratch single-task
baselines of RQ4 (GP hyperparameters fit on the target data only; see ``_misspec.py``).
"""
from __future__ import annotations

from collections.abc import Callable

from torch import Tensor

from ccvar_bo.baselines.random_search import propose_random
from ccvar_bo.baselines.rho_kg_apx import propose_rho_kg_apx
from ccvar_bo.baselines.rho_ts import propose_rho_ts
from ccvar_bo.baselines.rho_ucb import propose_rho_ucb
from ccvar_bo.core.recommend import (
    Recommender,
    cakmak_recommender,
    default_recommender,
)

Proposer = Callable[..., Tensor]

_PROPOSERS: dict[str, Proposer] = {
    "rho_ucb_mle": propose_rho_ucb,
    "rho_ts_mle": propose_rho_ts,
    "rho_kg": propose_rho_kg_apx,
    "random_search": propose_random,
}

_RECOMMENDERS: dict[str, Recommender] = {
    "rho_ucb_mle": default_recommender,    # Nguyen et al.: best posterior-mean CVaR over queried x
    "rho_ts_mle": default_recommender,
    "rho_kg": cakmak_recommender,          # Cakmak et al.: continuous posterior-mean CVaR
    "random_search": default_recommender,
}


def get_proposer(name: str) -> Proposer:
    if name not in _PROPOSERS:
        raise KeyError(f"Unknown method {name!r}; available: {sorted(_PROPOSERS)}")
    return _PROPOSERS[name]


def get_recommender(name: str) -> Recommender:
    if name not in _RECOMMENDERS:
        raise KeyError(f"Unknown method {name!r}; available: {sorted(_RECOMMENDERS)}")
    return _RECOMMENDERS[name]


__all__ = [
    "get_proposer",
    "get_recommender",
    "propose_random",
    "propose_rho_kg_apx",
    "propose_rho_ts",
    "propose_rho_ucb",
]
