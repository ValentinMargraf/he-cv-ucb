"""Heteroscedastic tail-spike testbed: the analytic 1+1D CVaR truth from
``notebooks/synthetic_ours_vs_mle.ipynb``.

Truth (loss; we MINIMIZE right-tail CVaR):

    b(x) = -1.00 exp(-(x-0.15)^2 / (2 * 0.07^2))     deep mean-bowl (the TRAP)
           -0.55 exp(-(x-0.72)^2 / (2 * 0.13^2))     shallow safe bowl
    s(x) =  2.50 exp(-(x-0.15)^2 / (2 * 0.10^2))     heteroscedastic amplitude
    psi(z) = exp(-z^2 / 2)
    f(x,w) = b(x) + s(x) * psi((w - 0.85) / 0.04)

The width-``rho=0.04`` context bump sits in the worst-alpha tail of ``W ~ U[0,1]``
*exactly above* the deepest mean-bowl at ``x=0.15``. So the mean-optimal design
(x~=0.15) is the CVaR-WORST design, while the true CVaR-minimizer is the safe
bowl at ``x~=0.72``. A global ell_w fit by MLE is dominated by the smooth bulk,
over-smooths the spike away, and its CVaR estimate collapses onto the mean ->
the standard CVaR-BO baselines (rho-UCB / rho-TS / rho-KG, all single MLE GP)
commit to the trap. The lengthscale-pool method keeps a well-specified
ell_w=0.04 surrogate alive and recovers x*.

The objective is analytic and cheap, so no truth cache is needed.
"""
from __future__ import annotations

import torch
from torch import Tensor

from ccvar_bo.problems.base import CVaRProblem

# Truth constants (match notebooks/synthetic_ours_vs_mle.ipynb exactly).
_C_SPIKE = 0.85    # spike location in the context tail
_RHO = 0.04        # spike width (the misspecification dial; this IS ell_w*)
_A_SPIKE = 2.5     # spike amplitude


def _g(t: Tensor, mu: float, s: float) -> Tensor:
    return torch.exp(-((t - mu) ** 2) / (2 * s ** 2))


class SpikeTestbedCVaR(CVaRProblem):
    """1+1D CVaR truth with a heteroscedastic tail spike on the env axis w.

    ``d_x = d_w = 1``; domain ``[0,1]^2``. Used by the ell_w-misspecification
    synthetic figure: fix ell_x = 0.10 (matched to the x-features), sweep ell_w
    over a pool bracketing the true spike width rho = 0.04.

    Many CVaR atoms (default 160) so the narrow width-0.04 spike is resolved by
    the empirical-CVaR atoms in the worst-alpha tail.
    """

    name = "spike_testbed"

    def __init__(self, m_atoms: int = 160, **kwargs) -> None:
        super().__init__(m_atoms=m_atoms, **kwargs)

    def _bounds_design(self) -> Tensor:
        return torch.tensor([[0.0], [1.0]])

    def _bounds_env(self) -> Tensor:
        return torch.tensor([[0.0], [1.0]])

    def _eval_joint(self, X_joint: Tensor) -> Tensor:
        x, w = X_joint[..., 0], X_joint[..., 1]
        b = -1.00 * _g(x, 0.15, 0.07) - 0.55 * _g(x, 0.72, 0.13)
        s = _A_SPIKE * _g(x, 0.15, 0.10)
        psi = torch.exp(-((w - _C_SPIKE) / _RHO) ** 2 / 2)
        return b + s * psi


class SpikeTestbedBerkInitCVaR(SpikeTestbedCVaR):
    """Spike testbed with a Berkenkamp-style RESTRICTED initial design.

    Identical truth to ``SpikeTestbedCVaR``, but the INITIAL Sobol design is kept
    out of the tail-spike support: ``w_init in [0, 0.70]`` (the spike lives at
    w=0.85 +- ~2*0.04 ~= [0.77, 0.93]). This reproduces the failure regime of
    Berkenkamp et al., "No-Regret BO with Unknown Hyperparameters": when the init
    never covers the sharp feature, an over-smoothed MLE ell_w assigns LOW
    posterior variance to the never-sampled tail (it believes far-away w is highly
    correlated with its data), so a UCB acquisition sees no reason to explore the
    tail, never discovers the spike, and stays trapped at the CVaR-worst design.
    With full-domain init the spike is found by chance and MLE self-corrects --
    which is why this restricted-init variant is the honest MLE-fails setting.
    """

    name = "spike_testbed_binit"

    def _init_bounds_env(self) -> Tensor:
        return torch.tensor([[0.0], [0.70]])


class SpikeTestbed2TrapCVaR(CVaRProblem):
    """Two-trap variant of the spike testbed with a DECOY CVaR optimum.

    Three design regions; minimize right-tail CVaR (alpha=0.9 = worst 10%):

      b(x)   = -1.00 G(x;0.15,0.07) - 0.90 G(x;0.78,0.10) - 0.50 G(x;0.45,0.10)
      spikeA = 2.5 G(x;0.15,0.10) * exp(-((w-0.85)/0.04)^2/2)   trap A tail spike
      spikeB = 2.5 G(x;0.78,0.10) * exp(-((w-0.20)/0.04)^2/2)   trap B tail spike
      f(x,w) = b(x) + spikeA + spikeB

    * Mean order A < B < C: an oversmoothed / MLE model (whose CVaR collapses to
      the mean) is drawn to the two deep bowls A and B -- BOTH of which are traps.
    * CVaR order C < A,B: the shallow bowl C at x~=0.45 has NO spike, so it is the
      true CVaR optimum. It only "loses" on the mean -- the deception.
    * The two spikes sit at disjoint contexts (w=0.85 and w=0.20), so discovering
      A's tail gives ZERO information about B's: "found one spike -> safe elsewhere"
      backfires, forcing per-design tail exploration.

    Analytic / cheap, so no truth cache. ``m_atoms`` default 160 resolves both
    width-0.04 spikes in the worst-alpha tail.
    """

    name = "spike_testbed_2trap"

    def __init__(self, m_atoms: int = 160, **kwargs) -> None:
        super().__init__(m_atoms=m_atoms, **kwargs)

    def _bounds_design(self) -> Tensor:
        return torch.tensor([[0.0], [1.0]])

    def _bounds_env(self) -> Tensor:
        return torch.tensor([[0.0], [1.0]])

    def _eval_joint(self, X_joint: Tensor) -> Tensor:
        x, w = X_joint[..., 0], X_joint[..., 1]
        b = (
            -1.00 * _g(x, 0.15, 0.07)
            - 0.90 * _g(x, 0.78, 0.10)
            - 0.50 * _g(x, 0.45, 0.10)
        )
        spike_a = _A_SPIKE * _g(x, 0.15, 0.10) * torch.exp(-((w - 0.85) / _RHO) ** 2 / 2)
        spike_b = _A_SPIKE * _g(x, 0.78, 0.10) * torch.exp(-((w - 0.20) / _RHO) ** 2 / 2)
        return b + spike_a + spike_b
