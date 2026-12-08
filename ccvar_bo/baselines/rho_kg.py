"""Risk-averse rho-KG approximation via qLogNEI + CVaR risk measure.

Phase-1 note: this is the rho-KG *approximation* described in the BoTorch
risk-averse BO tutorial -- ``qLogNoisyExpectedImprovement`` composed with a
``CVaR`` ``RiskMeasureMCObjective`` and an ``InputPerturbation`` input
transform that broadcasts the W-atom set over the environment slots of the
joint candidate.  The full one-shot ``qKnowledgeGradient`` with a risk
measure is a deferred refinement; the qLogNEI+CVaR composition is the
standard and well-tested recipe in BoTorch 0.17 and is referred to
throughout as ``rho_kg`` in the rest of the repo.
"""
from __future__ import annotations

import math

import torch
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.acquisition.risk_measures import CVaR, RiskMeasureMCObjective, VaR
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.input import InputPerturbation
from botorch.optim.optimize import optimize_acqf
from botorch.sampling.normal import SobolQMCNormalSampler
from torch import Tensor

from ccvar_bo.core.cvar import get_entropic_theta, get_risk
from ccvar_bo.problems.base import CVaRProblem


# --- memory guards -----------------------------------------------------------
# qLogNEI expands EVERY baseline point into all M W-atoms (InputPerturbation), so
# its baseline covariance holds (n_baseline * M)^2 float64 entries. On reactor
# (M=256, n=56) that is 1.53 GB per matrix and the peak blew past 24 GB -- every
# reactor rho_kg seed died (0/10) while SPEAR (M=42) and pushing (M=30) finished.
# The atom count, not the dimension, is the driver.
#
# Two knobs bound it, neither touching the atom set (so the CVaR objective and the
# worst-atom lacing keep full tail resolution):
#   DEFAULT_MAX_BASELINE     cap the qLogNEI baseline at the k best-so-far points.
#                            This is prune_inferior_points' intent done up front --
#                            NEI's incumbent is set by the best points; inferior
#                            ones contribute ~nothing. BoTorch's own prune_baseline
#                            cannot help here: it materializes the full expanded
#                            posterior before pruning, i.e. it OOMs on the way in.
#   DEFAULT_INIT_BATCH_LIMIT chunk optimize_acqf's raw-init instead of evaluating
#                            all raw_samples x M rows at once. Pure evaluation
#                            order -- it does not change the selected point.
# At k=8, M=256: (8*256)^2*8 = 34 MB. Override via the max_baseline argument.
DEFAULT_MAX_BASELINE = 8
DEFAULT_INIT_BATCH_LIMIT = 16


def _select_baseline(train_X: Tensor, train_Y: Tensor, max_baseline: int | None) -> Tensor:
    """The k lowest-loss rows of ``train_X`` (all of it when under the cap).

    Losses are minimized here, so the k smallest ``train_Y`` are the incumbent
    candidates that qLogNEI's baseline actually needs.
    """
    if max_baseline is None or train_X.shape[0] <= max_baseline:
        return train_X
    keep = torch.topk(train_Y.view(-1), k=max_baseline, largest=False).indices
    return train_X[keep]


class _NegEntropicRisk(RiskMeasureMCObjective):
    """qLogNEI-compatible entropic risk objective, right-tail / minimization.

    Returns ``-rho_theta[y]`` with ``rho_theta(y) = (1/theta) log mean exp(theta*y)``
    so the acquisition (which maximizes) drives the entropic risk DOWN -- mirroring
    how BoTorch's ``CVaR``/``VaR`` return the negated right-tail risk. Unlike CVaR's
    mean-of-tail, entropic is not sign-symmetric, so we scalarize WITHOUT negating
    and apply the minus explicitly."""

    def __init__(self, theta: float, n_w: int) -> None:
        super().__init__(n_w=n_w, preprocessing_function=lambda s: s.squeeze(-1))
        self.theta = float(theta)

    def forward(self, samples: Tensor, X: Tensor | None = None) -> Tensor:
        prepared = self._prepare_samples(samples)            # (..., q, n_w) = y
        t = self.theta
        ent = (torch.logsumexp(t * prepared, dim=-1) - math.log(prepared.shape[-1])) / t
        return -ent


def _attach_input_perturbation(
    model: SingleTaskGP,
    problem: CVaRProblem,
) -> InputPerturbation:
    """Build an ``InputPerturbation`` that injects W_atoms into the env slots."""
    # Build a perturbation tensor of shape (M, d) that is zero on the design
    # slots and equal to W_atoms on the env slots.
    M = problem.W_atoms.shape[0]
    perturbation = torch.zeros(M, problem.d, dtype=problem.dtype, device=problem.device)
    perturbation[:, problem.d_x :] = problem.W_atoms
    # Bounds clamp the perturbed inputs to the joint domain.
    transform = InputPerturbation(
        perturbation_set=perturbation,
        bounds=problem.bounds_joint,
    )
    return transform


def propose_rho_kg(
    model: SingleTaskGP,
    problem: CVaRProblem,
    train_X: Tensor,
    train_Y: Tensor,
    alpha: float,
    num_restarts: int = 5,
    raw_samples: int = 128,
    mc_samples: int = 64,
    prune_baseline: bool = False,
    batch_limit: int = 5,
    init_batch_limit: int | None = DEFAULT_INIT_BATCH_LIMIT,
    max_baseline: int | None = DEFAULT_MAX_BASELINE,
) -> Tensor:
    """Pick the next (x, w) pair via qNEI with a CVaR risk measure.

    The acquisition is optimized over the *design* domain only -- the W slots
    of every candidate are filled with zeros and overwritten by the
    ``InputPerturbation`` so the surrogate sees the M atoms at each candidate
    design.  The selected design is paired with the W-atom that yields the
    largest posterior mean (the realized worst-case under the surrogate),
    giving one true (x, w) evaluation per BO iteration.
    """
    d_x = problem.d_x
    d_w = problem.d_w

    # Snapshot any existing transform and install the W-perturbation.
    original_tf = getattr(model, "input_transform", None)
    perturb_tf = _attach_input_perturbation(model, problem)
    if original_tf is None:
        model.input_transform = perturb_tf
    else:
        # Compose: first the standard transform, then perturb on the (already
        # normalized) inputs.  In Phase 1 the model carries no input transform
        # of its own (we normalize via SingleTaskGP defaults below), so we
        # simply replace.
        model.input_transform = perturb_tf

    try:
        M = problem.W_atoms.shape[0]
        # Apply the -1 weighting trick used in vanilla EI: BoTorch CVaR/VaR treat
        # the *lower* tail (BoTorch maximizes); we flip the model output so the
        # lower tail of -y is the upper tail of y. The active risk measure selects
        # which objective is built (entropic carries its own sign handling).
        def _negate(samples: Tensor) -> Tensor:
            return -samples.squeeze(-1)

        risk = get_risk()
        if risk == "var":
            objective = VaR(alpha=alpha, n_w=M, preprocessing_function=_negate)
        elif risk == "entropic":
            objective = _NegEntropicRisk(get_entropic_theta(), n_w=M)
        else:
            objective = CVaR(alpha=alpha, n_w=M, preprocessing_function=_negate)

        # Baseline points: the joint X already evaluated, capped to the best
        # max_baseline of them (see the memory-guard note above -- the full set is
        # expanded by M atoms inside qLogNEI and squares into the covariance).
        X_baseline = _select_baseline(train_X, train_Y, max_baseline)

        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([mc_samples]))
        acqf = qLogNoisyExpectedImprovement(
            model=model,
            X_baseline=X_baseline,
            sampler=sampler,
            objective=objective,
            prune_baseline=prune_baseline,
        )

        # Optimize over design-only bounds; pad W slots with zero so that
        # InputPerturbation overwrites them with each atom.
        bounds = problem.bounds_joint.clone()
        # Force the env slots to be a degenerate point at 0, so optimize_acqf
        # only varies the design slots.  InputPerturbation overwrites them.
        bounds[0, d_x:] = 0.0
        bounds[1, d_x:] = 0.0

        candidate, _ = optimize_acqf(
            acq_function=acqf,
            bounds=bounds,
            q=1,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            options={"batch_limit": batch_limit, "maxiter": 100,
                     **({"init_batch_limit": init_batch_limit} if init_batch_limit else {})},
        )
        candidate = candidate.detach().view(1, problem.d)
    finally:
        # Restore the original transform (or remove the perturbation entirely)
        # so the surrogate is risk-neutral again for subsequent fits.
        if original_tf is None:
            try:
                del model.input_transform
            except AttributeError:
                pass
        else:
            model.input_transform = original_tf

    # Pair the chosen design with the W-atom that yields the highest posterior
    # mean (the empirical worst-case w under the surrogate).  This way each
    # iteration commits one real (x, w) evaluation.
    x_design = candidate[:, :d_x]
    W_atoms = problem.W_atoms
    M = W_atoms.shape[0]
    x_rep = x_design.expand(M, d_x)
    X_joint = torch.cat([x_rep, W_atoms], dim=-1)
    with torch.no_grad():
        posterior = model.posterior(X_joint)
        mu = posterior.mean.view(M)
    worst_atom = int(torch.argmax(mu).item())
    chosen = torch.cat(
        [x_design[0], W_atoms[worst_atom]], dim=-1
    ).view(1, problem.d)
    return chosen
