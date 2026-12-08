"""SPEAR SAT-config CVaR-over-instances problem (Hutter-2014 EPM matrix oracle).

x = solver config (26 normalized params); w = SAT instance, embedded by its
138-dim SATzilla feature vector. The continuous joint (x, w) domain is a
relaxation of a discrete grid: evaluate() snaps x to the nearest of 1000
pre-evaluated configs and w to the nearest of 604 real instances, then looks
up log10(capped runtime) in the SWV matrix. CVaR is the worst-alpha tail of
runtime over the instance distribution; true_cvar is exact over all instances.
Only SWV is used (IBM is timeout-degenerate). Negative-control benchmark.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ccvar_bo.core.cvar import risk_aggregate_np
from ccvar_bo.problems.base import CVaRProblem

_NPZ = Path(__file__).resolve().parents[2] / "_aclib_spear.npz"


def _clean_features(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop nan columns; robust 2/98-percentile min-max clip to [0,1].

    Returns (Wfeat[n, d_w], good_col_mask[138]).
    """
    good = ~np.isnan(F).any(axis=0)
    Fg = F[:, good]
    lo = np.nanpercentile(Fg, 2, axis=0)
    hi = np.nanpercentile(Fg, 98, axis=0)
    rng = np.where(hi - lo < 1e-9, 1.0, hi - lo)
    Wz = np.clip((Fg - lo) / rng, 0.0, 1.0)
    return Wz.astype(np.float64), good


def _pca_reduce(F: np.ndarray, k: int) -> np.ndarray:
    """Project cleaned features onto top-k PCs, then min-max to [0,1] per dim.

    Deterministic (numpy SVD, no random state). Mean-centres, takes the top-k
    right singular vectors, projects, and renormalises so the reduced features
    keep the [0,1] bound convention used by _bounds_env / the atoms / snapping.
    """
    mu = F.mean(axis=0)
    U, S, Vt = np.linalg.svd(F - mu, full_matrices=False)
    Z = (F - mu) @ Vt[:k].T                       # (n, k)
    lo, hi = Z.min(axis=0), Z.max(axis=0)
    rng = np.where(hi - lo < 1e-12, 1.0, hi - lo)
    return np.clip((Z - lo) / rng, 0.0, 1.0).astype(np.float64)


class SpearMatrixCVaR(CVaRProblem):
    """SPEAR SWV runtime matrix as a CVaR-over-instances BO problem."""

    name = "spear_swv"

    def __init__(self, m_atoms: int = 30, pca_dim: int | None = None,
                 **kwargs) -> None:
        """pca_dim: if set, reduce the cleaned SATzilla features to this many
        principal components (deterministic SVD) and renormalise to [0,1].

        The 138 cleaned features are extremely redundant (PCA-10 retains 99% of
        feature variance and ~92% of instance-hardness predictability), so the
        full-dim joint GP overfits (ARD lengthscales swing 0->1e6). Reducing w
        gives the surrogate a learnable input WITHOUT changing the objective:
        true_cvar() is exact over all 604 real instances (config-indexed) and is
        untouched by the embedding; only the GP input and the w->instance
        snapping see the reduced features.
        """
        self._pca_dim = pca_dim
        data = np.load(_NPZ, allow_pickle=True)
        cutoff = float(data["cutoff"])
        self._cutoff = cutoff

        # runtime matrix: censored / out-of-range -> cutoff, then cap.
        R = np.asarray(data["swv_R"], dtype=np.float64)          # (604, 1000)
        Rc = np.where((R < 0) | (R >= cutoff), cutoff, R)
        self._Rc_np = np.clip(Rc, 0.0, cutoff)

        # config params -> per-column min-max to [0,1].
        CFG = np.asarray(data["CFG"], dtype=np.float64)          # (1000, 26)
        clo, chi = CFG.min(0), CFG.max(0)
        crng = np.where(chi - clo < 1e-9, 1.0, chi - clo)
        Xcfg = (CFG - clo) / crng

        # instance features -> cleaned/normalized (sets d_w).
        Wfeat, _good = _clean_features(np.asarray(data["swv_F"], dtype=np.float64))
        if pca_dim is not None and pca_dim < Wfeat.shape[1]:
            Wfeat = _pca_reduce(Wfeat, pca_dim)
        self._Wfeat_np = Wfeat

        # tensors used by hooks (must exist BEFORE super().__init__, which calls
        # _bounds_* and _make_atoms).
        self._d_w_eff = Wfeat.shape[1]
        self._Xcfg = torch.as_tensor(Xcfg, dtype=torch.double)
        self._Wfeat = torch.as_tensor(Wfeat, dtype=torch.double)
        self._Rc = torch.as_tensor(self._Rc_np, dtype=torch.double)

        super().__init__(m_atoms=m_atoms, **kwargs)

    # --- bounds ---------------------------------------------------------
    def _bounds_design(self) -> Tensor:
        return torch.stack([torch.zeros(26, dtype=torch.double),
                            torch.ones(26, dtype=torch.double)])

    def _bounds_env(self) -> Tensor:
        d = self._d_w_eff
        return torch.stack([torch.zeros(d, dtype=torch.double),
                            torch.ones(d, dtype=torch.double)])

    # --- discrete real-instance atoms -----------------------------------
    def _make_atoms(self, m: int) -> Tensor:
        """CVaR atoms = a fixed sample of REAL instance feature rows."""
        T = self._Wfeat.shape[0]
        if m >= T:
            idx = torch.arange(T)
        else:
            g = torch.Generator().manual_seed(0)
            idx = torch.randperm(T, generator=g)[:m].sort().values
        return self._Wfeat[idx].to(dtype=self.dtype, device=self.device)

    # --- snap helpers ---------------------------------------------------
    def _x_to_cfg(self, X: Tensor) -> Tensor:
        """Nearest config index for each design row (L2 in normalized param space)."""
        Xn = X.detach().to(dtype=torch.double).reshape(-1, self.d_x)
        d2 = ((Xn[:, None, :] - self._Xcfg[None, :, :]) ** 2).sum(-1)
        return torch.argmin(d2, dim=1)

    def _w_to_inst(self, W: Tensor) -> Tensor:
        """Nearest real-instance index for each env row (L2 in feature space)."""
        Wn = W.detach().to(dtype=torch.double).reshape(-1, self.d_w)
        d2 = ((Wn[:, None, :] - self._Wfeat[None, :, :]) ** 2).sum(-1)
        return torch.argmin(d2, dim=1)

    # --- evaluation -----------------------------------------------------
    def _eval_joint(self, X_joint: Tensor) -> Tensor:
        X = X_joint.detach().to(dtype=torch.double).reshape(-1, self.d)
        cfg = self._x_to_cfg(X[:, : self.d_x])
        inst = self._w_to_inst(X[:, self.d_x :])
        rt = self._Rc[inst, cfg]                       # (n,) capped runtime
        return torch.log10(rt + 1.0).to(dtype=self.dtype, device=self.device)

    # --- exact oracle (override Sobol/MC default) -----------------------
    def true_cvar(self, X_design: Tensor, alpha: float, n_w: int = 0,
                  sobol_seed: int = 0) -> Tensor:
        """Exact ACTIVE-risk oracle over ALL 604 instances (n_w / sobol_seed ignored).

        Right-tail (worst capped runtimes) risk of the SNAPPED config; the measure
        (CVaR / VaR / entropic) follows the process-wide ``set_risk`` selection, so
        the oracle and metric match the acquisition's measure.
        """
        cfg = self._x_to_cfg(X_design).cpu().numpy()
        Rc = self._Rc_np
        out = np.empty(len(cfg), dtype=np.float64)
        for i, c in enumerate(cfg):
            out[i] = risk_aggregate_np(Rc[:, c], alpha)
        return torch.as_tensor(out, dtype=self.dtype, device=self.device)

    def oracle_design_grid(self) -> Tensor:
        """Exact design candidates for the oracle = the 1000 real config rows."""
        return self._Xcfg.to(dtype=self.dtype, device=self.device)


class SpearMatrixPCA10CVaR(SpearMatrixCVaR):
    """SPEAR SWV with the env features reduced to 10 PCs (see _pca_reduce).

    The full-138 joint GP overfits in high-d (ARD lengthscales swing 0..1e6,
    inference-regret rises above the init incumbent). PCA-10 keeps 99% of feature
    variance and ~92% of instance-hardness predictability, so the objective (exact
    config-indexed true_cvar over all 604 instances) is unchanged while the GP
    input becomes learnable. Same alpha=0.7 / oracle / snapping as the parent.
    """

    name = "spear_swv_pca10"

    def __init__(self, m_atoms: int = 30, **kwargs) -> None:
        super().__init__(m_atoms=m_atoms, pca_dim=10, **kwargs)


class SpearMatrixPCA20CVaR(SpearMatrixCVaR):
    """SPEAR SWV with the env features reduced to 20 PCs (robustness variant)."""

    name = "spear_swv_pca20"

    def __init__(self, m_atoms: int = 30, **kwargs) -> None:
        super().__init__(m_atoms=m_atoms, pca_dim=20, **kwargs)
