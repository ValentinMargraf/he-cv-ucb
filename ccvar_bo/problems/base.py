"""Base class for Tier-1 CVaR problems with a joint (x, w) domain."""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor
from torch.quasirandom import SobolEngine

from ccvar_bo.core.cvar import cvar_empirical

# Deterministic seeds so atoms and dense MC are reproducible across runs.
_W_ATOMS_SEED = 0
_DENSE_W_SEED = 12345
_DEFAULT_M_ATOMS = 30
_DEFAULT_DENSE_N = 100_000


class CVaRProblem(ABC):
    """Abstract base for CVaR-over-environments BO problems.

    Subclasses define the design and environment bounds plus the joint-evaluation
    function. The base class draws ``M`` Sobol atoms once at construction time and
    provides a dense Monte-Carlo CVaR oracle (with in-memory caching keyed by the
    design grid).
    """

    name: str = "abstract"

    # Environment-w law over the (normalized) env box. ``None`` = uniform (default,
    # the repo's standard). A ``(loc, scale)`` pair selects a per-dim TRUNCATED
    # NORMAL on the normalized [0,1] env coordinate (Nguyen / BayesOpt-LV uses
    # loc=0.5, scale=0.125), applied via inverse-CDF to the Sobol draws so the
    # low-discrepancy structure is preserved.
    env_truncnorm: tuple[float, float] | None = None

    def __init__(
        self,
        m_atoms: int = _DEFAULT_M_ATOMS,
        dtype: torch.dtype = torch.double,
        device: torch.device | None = None,
    ) -> None:
        self.dtype = dtype
        self.device = device or torch.device("cpu")
        self.m_atoms = m_atoms

        bounds_design = self._bounds_design().to(dtype=dtype, device=self.device)
        bounds_env = self._bounds_env().to(dtype=dtype, device=self.device)
        self.bounds_design: Tensor = bounds_design
        self.bounds_env: Tensor = bounds_env
        self.bounds_joint: Tensor = torch.cat([bounds_design, bounds_env], dim=-1)

        # Optional RESTRICTED region for the *initial* Sobol design (the
        # Berkenkamp setup: keep the initial data away from the sharp feature so
        # an MLE surrogate over-smooths and stays trapped). Defaults to the full
        # joint bounds; problems override _init_bounds_design / _init_bounds_env.
        init_design = self._init_bounds_design().to(dtype=dtype, device=self.device)
        init_env = self._init_bounds_env().to(dtype=dtype, device=self.device)
        self.init_bounds_joint: Tensor = torch.cat([init_design, init_env], dim=-1)

        self.d_x = bounds_design.shape[-1]
        self.d_w = bounds_env.shape[-1]
        self.d = self.d_x + self.d_w

        self.W_atoms: Tensor = self._make_atoms(m_atoms)

    # --- subclass hooks -------------------------------------------------

    @abstractmethod
    def _bounds_design(self) -> Tensor:
        """Return a ``(2, d_x)`` tensor of design bounds."""

    @abstractmethod
    def _bounds_env(self) -> Tensor:
        """Return a ``(2, d_w)`` tensor of environment bounds."""

    @abstractmethod
    def _eval_joint(self, X_joint: Tensor) -> Tensor:
        """Evaluate the underlying function (no negation) at ``(n, d)`` inputs."""

    def _init_bounds_design(self) -> Tensor:
        """Design bounds for the INITIAL Sobol design (default: full bounds)."""
        return self._bounds_design()

    def _init_bounds_env(self) -> Tensor:
        """Env bounds for the INITIAL Sobol design (default: full bounds)."""
        return self._bounds_env()

    # --- public API -----------------------------------------------------

    def evaluate(self, X_joint: Tensor) -> Tensor:
        """Evaluate the objective at joint ``(n, d)`` inputs; returns ``(n,)``."""
        X_joint = X_joint.to(dtype=self.dtype, device=self.device)
        return self._eval_joint(X_joint).to(dtype=self.dtype)

    def evaluate_on_atoms(self, X_design: Tensor) -> Tensor:
        """Evaluate at the cartesian product of ``X_design`` and ``W_atoms``.

        Args:
            X_design: ``(n, d_x)`` design points.

        Returns:
            ``(n, M)`` tensor of objective values.
        """
        X_design = X_design.to(dtype=self.dtype, device=self.device)
        n = X_design.shape[0]
        M = self.W_atoms.shape[0]
        x_rep = X_design.unsqueeze(1).expand(n, M, self.d_x)
        w_rep = self.W_atoms.unsqueeze(0).expand(n, M, self.d_w)
        X_joint = torch.cat([x_rep, w_rep], dim=-1)
        Y = self.evaluate(X_joint).reshape(n, M)
        return Y

    def true_cvar(
        self,
        X_design: Tensor,
        alpha: float,
        n_w: int = _DEFAULT_DENSE_N,
        sobol_seed: int = _DENSE_W_SEED,
    ) -> Tensor:
        """Dense Monte-Carlo CVaR oracle on a fresh Sobol w-sample.

        Args:
            X_design: ``(n, d_x)`` design candidates.
            alpha: CVaR confidence level.
            n_w: number of Sobol w-samples.
            sobol_seed: seed for the Sobol engine.

        Returns:
            ``(n,)`` tensor of dense-MC CVaR estimates.
        """
        X_design = X_design.to(dtype=self.dtype, device=self.device)
        W = self._env_sample(n_w, seed=sobol_seed)
        n = X_design.shape[0]
        # Stream over design points to keep memory bounded for large n_w.
        out = torch.empty(n, dtype=self.dtype, device=self.device)
        chunk = max(1, min(64, n))
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            x_block = X_design[start:end]
            b = x_block.shape[0]
            x_rep = x_block.unsqueeze(1).expand(b, n_w, self.d_x)
            w_rep = W.unsqueeze(0).expand(b, n_w, self.d_w)
            X_joint = torch.cat([x_rep, w_rep], dim=-1)
            Y = self.evaluate(X_joint).reshape(b, n_w)
            out[start:end] = cvar_empirical(Y, alpha)
        return out

    # --- helpers --------------------------------------------------------

    def _make_atoms(self, m: int) -> Tensor:
        return self._env_sample(m, seed=_W_ATOMS_SEED)

    def _sobol_in_bounds(self, bounds: Tensor, n: int, seed: int) -> Tensor:
        d = bounds.shape[-1]
        engine = SobolEngine(dimension=d, scramble=True, seed=seed)
        u = engine.draw(n, dtype=self.dtype).to(self.device)
        lo, hi = bounds[0], bounds[1]
        return lo + u * (hi - lo)

    def _env_sample(self, n: int, seed: int) -> Tensor:
        """Sample ``n`` env points in ``bounds_env``. Uniform by default; a
        per-dim truncated normal on the normalized [0,1] coord if ``env_truncnorm``
        is set (applied via inverse-CDF to Sobol draws to keep low-discrepancy)."""
        d = self.d_w
        engine = SobolEngine(dimension=d, scramble=True, seed=seed)
        u = engine.draw(n, dtype=self.dtype).to(self.device)
        lo, hi = self.bounds_env[0], self.bounds_env[1]
        if self.env_truncnorm is None:
            return lo + u * (hi - lo)
        loc, scale = self.env_truncnorm
        std = torch.distributions.Normal(
            torch.zeros((), dtype=self.dtype), torch.ones((), dtype=self.dtype))
        a = (0.0 - loc) / scale          # truncation bounds in standard-normal units
        b = (1.0 - loc) / scale
        Phi_a, Phi_b = std.cdf(torch.tensor(a)), std.cdf(torch.tensor(b))
        u = u.clamp(1e-6, 1 - 1e-6)      # avoid icdf -> +-inf
        z = std.icdf(Phi_a + u * (Phi_b - Phi_a))
        x01 = (loc + scale * z).clamp(0.0, 1.0)   # normalized env coord in [0,1]
        return lo + x01 * (hi - lo)
