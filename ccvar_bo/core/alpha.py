"""Convert between the recipe and BoTorch α conventions.

Recipe convention: α=0.1 means "worst 10% right tail".
BoTorch / cvar_empirical convention: α=0.9 = confidence level → top 10%.
"""
from __future__ import annotations


def recipe_to_bot(recipe_alpha: float) -> float:
    """Convert recipe α (fraction of worst values) to BoTorch α (confidence).

    Both inputs and outputs lie in the open interval (0, 1).

    Raises:
        ValueError: if ``recipe_alpha`` is not in (0, 1).
    """
    if not 0.0 < recipe_alpha < 1.0:
        raise ValueError(f"recipe_alpha must be in (0, 1), got {recipe_alpha}")
    return 1.0 - recipe_alpha


def bot_to_recipe(bot_alpha: float) -> float:
    """Convert BoTorch α (confidence level) back to recipe α (fraction of worst).

    Inverse of :func:`recipe_to_bot`. Both inputs and outputs lie in (0, 1).

    Raises:
        ValueError: if ``bot_alpha`` is not in (0, 1).
    """
    if not 0.0 < bot_alpha < 1.0:
        raise ValueError(f"bot_alpha must be in (0, 1), got {bot_alpha}")
    return 1.0 - bot_alpha
