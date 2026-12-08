"""Core utilities: seeding, CVaR, metrics, and the BO loop.

Only leaf modules (no further intra-`core` deps) are imported at package
init to keep the import graph acyclic. Import `run_bo`, `BOResult`,
`inference_regret`, and `posterior_cvar_recommendation` from
`ccvar_bo.core.loop` / `ccvar_bo.core.metrics` directly.
"""
from __future__ import annotations

from ccvar_bo.core.cvar import cvar_empirical, cvar_of_gaussian
from ccvar_bo.core.seeding import seed_all

__all__ = [
    "cvar_empirical",
    "cvar_of_gaussian",
    "seed_all",
]
