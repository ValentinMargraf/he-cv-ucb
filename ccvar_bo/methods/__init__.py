"""Our method (HE-CV-UCB) and the transfer-aware baselines over the same candidate pool.

Mirrors ``baselines/__init__.py``; consulted first by ``core/dispatch.py``.
  - transfer_ucb         : HE-CV-UCB (Algorithm 1) over the transferred candidate pool
  - transfer_select_{ucb,ts,kg} : highest-marginal-likelihood surrogate + CV-UCB / CV-TS / rho-KG^apx
  - transfer_bma_ucb     : marginal-likelihood-weighted mixture + CV-UCB
"""
from __future__ import annotations

from collections.abc import Callable

from torch import Tensor

from ccvar_bo.methods.transfer_baselines import (
    propose_transfer_bma_ucb,
    propose_transfer_select_kg,
    propose_transfer_select_ts,
    propose_transfer_select_ucb,
    recommend_transfer_bma,
    recommend_transfer_select,
    recommend_transfer_select_kg,
)
from ccvar_bo.methods.transfer_ucb import (
    propose_transfer_ucb,
    recommend_tracked_rules_transfer_ucb,
    recommend_transfer_ucb,
)

Proposer = Callable[..., object]   # may return Tensor or (Tensor, dict)
Recommender = Callable[..., Tensor]

_PROPOSERS: dict[str, Proposer] = {
    "transfer_ucb": propose_transfer_ucb,
    "transfer_select_ucb": propose_transfer_select_ucb,
    "transfer_select_ts": propose_transfer_select_ts,
    "transfer_select_kg": propose_transfer_select_kg,
    "transfer_bma_ucb": propose_transfer_bma_ucb,
}
_RECOMMENDERS: dict[str, Recommender] = {
    "transfer_ucb": recommend_transfer_ucb,
    "transfer_select_ucb": recommend_transfer_select,
    "transfer_select_ts": recommend_transfer_select,
    "transfer_select_kg": recommend_transfer_select_kg,
    "transfer_bma_ucb": recommend_transfer_bma,
}
# Logs every recommendation rule (medoid / pessimistic / borda / ...) each iteration,
# so the recommender comparison in the appendix needs no re-running.
_MULTI_RULE_RECOMMENDERS = {
    "transfer_ucb": recommend_tracked_rules_transfer_ucb,
}


def get_proposer(name: str) -> Proposer:
    if name not in _PROPOSERS:
        raise KeyError(name)
    return _PROPOSERS[name]


def get_recommender(name: str) -> Recommender:
    if name not in _RECOMMENDERS:
        raise KeyError(name)
    return _RECOMMENDERS[name]


def get_multi_recommender(name: str):
    """Return a ``{rule: x_hat}`` multi-recommender for ``name``, or ``None``."""
    return _MULTI_RULE_RECOMMENDERS.get(name)


__all__ = [
    "get_proposer",
    "get_recommender",
    "get_multi_recommender",
    "propose_transfer_ucb",
    "recommend_transfer_ucb",
]
