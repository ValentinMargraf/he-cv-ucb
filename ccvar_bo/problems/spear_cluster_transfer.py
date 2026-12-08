"""SPEAR sub-family LOCO transfer: cluster the 604 SWV instances into K structural
sub-families (k-means on PCA-10 SATzilla features), hold ONE cluster out as the
target task, and build a credal POOL = one frozen ExpertTheta per SOURCE cluster
(leave-one-cluster-out). TRUTH = the held-out cluster's real config-indexed CVaR;
each source expert is offline-fit on its own cluster's runtime samples -- exactly
like microgrid sites / warfarin cohorts / ORd AP-models.

This is the BO-loop counterpart of the static gate `_spear_cluster_transfer_gate*`
(which showed a statistical TIE on the well-posed clusters + big headroom in
pool-best). The open question the loop tests, that the static gate CANNOT: does
active lacing manufacture enough falsifying evidence for ELIMINATION to prune the
pathological (tiny-tail-ell_w) members, unlike the passive static pick?

The K cluster experts are deterministic (seed 1000+c, n_offline fixed), so they are
fit ONCE and cached to a small JSON (`_spear_cluster_experts.json`) next to the
npz -- a tiny, inspectable, pullable "trained pool" (37 floats x K, not GP models).
Every target reuses the same K experts and selects the other K-1 as sources.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ccvar_bo.problems._transfer import ExpertTheta, fit_expert_theta
from ccvar_bo.problems.spear_matrix import _NPZ, SpearMatrixPCA10CVaR

_K = 8
_N_OFFLINE = 300
_ATOMS_SEED = 7
_EXPERTS_JSON = _NPZ.parent / "_spear_cluster_experts.json"

# --- BO-sourced experts (phase B, mirrors reactor _bo_source_snapshots) -------------
# Each SOURCE cluster expert = a real rho_ucb CVaR-BO run on that cluster's own config-
# optimisation task, snapshotted at several budgets (the GP you'd have had at that iter).
# Early snapshot = under-explored -> oversmoother; late = resolver. The alternative to the
# uniform/offline space-fill fit; select which via expert_source="bo".
_BO_SNAPSHOT_BUDGETS = (30, 60, 90, 120)
_BO_N_INIT = 20
_BO_EXPERTS_JSON = _NPZ.parent / "_spear_cluster_bo_experts.json"      # monolithic (local build)
_BO_EXT_BUDGETS = (200, 300)   # long-run snapshots (separate file; elder @30/60/90/120 untouched)
# 3-KERNEL pool (A/B vs matern-only): each cluster's snapshots are fit with ITS assigned kernel,
# round-robin by CLUSTER INDEX (target-independent, so each per-cluster file is buildable alone
# and any held-out target still sees all 3 kernels across its sources). Mirrors reactor's
# _POOL_KERNELS but keyed on c (reactor keys on source-enumeration j). One run to 300 -> all budgets.
_BO_POOL_KERNELS = ("matern_1.5", "matern_2.5", "rbf")
_BO_K3_BUDGETS = (30, 60, 90, 120, 200, 300)
def _bo_cluster_json(c: int):                                          # per-cluster (parallel build)
    return _NPZ.parent / f"_spear_cluster_bo_experts_c{c}.json"
def _bo_cluster_json_ext(c: int):                                      # long-run (e.g. @300) -- separate
    return _NPZ.parent / f"_spear_cluster_bo_experts_c{c}_ext.json"
def _bo_cluster_json_k3(c: int):                                       # 3-kernel pool -- separate
    return _NPZ.parent / f"_spear_cluster_bo_experts_c{c}_k3.json"


class SpearClusterTransferCVaR(SpearMatrixPCA10CVaR):
    """Held-out-cluster SPEAR transfer problem (d_x=26 config, d_w=10 PCA env).

    TRUTH = exact alpha-CVaR over the TARGET cluster's real instances; POOL = one
    frozen ExpertTheta per other (source) cluster. Reuses the parent's config/
    instance snapping and log-runtime eval; only the instance SET (atoms, snap
    target, oracle) is restricted to the held-out cluster, and expert_thetas is
    added.
    """

    name = "spear_cluster_tr"

    def __init__(self, target: int = 0, K: int = _K, m_atoms: int = 48,
                 n_offline: int = _N_OFFLINE, fit_experts: bool = True,
                 ls_min: float = 0.0, experts_path: str | None = None,
                 expert_source: str = "uniform", bo_budget: int = 120,
                 kernels3: bool = False, **kwargs) -> None:
        self._target_cluster = int(target)
        self._K = int(K)
        self._n_offline = int(n_offline)
        self._ls_min = float(ls_min)
        self._experts_path = Path(experts_path) if experts_path else _EXPERTS_JSON
        self._expert_source = expert_source
        self._bo_budget = int(bo_budget)
        self._kernels3 = bool(kernels3)
        self._labels = None
        # parent builds _Xcfg / _Wfeat(PCA10) / _Rc(_np) then calls _make_atoms (ours).
        super().__init__(m_atoms=m_atoms, **kwargs)
        self.expert_thetas: list[ExpertTheta] = []
        if fit_experts and expert_source == "bo":
            # BO-sourced pool: source clusters' rho_ucb snapshots at bo_budget (pre-built).
            # kernels3 -> 3-kernel round-robin pool (_k3.json); else matern-only.
            self.expert_thetas = _load_bo_source_experts(self._target_cluster, self._K,
                                                         self._bo_budget, self._kernels3)
        elif fit_experts:
            all_thetas = self._load_or_fit_all_experts()
            self.expert_thetas = [all_thetas[c] for c in range(self._K)
                                  if c != self._target_cluster]

    # --- cluster bookkeeping -------------------------------------------
    def _ensure_labels(self) -> None:
        if self._labels is not None:
            return
        from sklearn.cluster import KMeans
        self._labels = KMeans(n_clusters=self._K, random_state=0,
                              n_init=10).fit_predict(self._Wfeat_np)
        self._tgt_idx = np.where(self._labels == self._target_cluster)[0]
        self._tgt_idx_t = torch.as_tensor(self._tgt_idx, dtype=torch.long)

    # --- target-cluster-restricted hooks -------------------------------
    def _make_atoms(self, m: int) -> Tensor:
        """CVaR atoms = a fixed sample of the TARGET cluster's real instances."""
        self._ensure_labels()
        tgt = self._tgt_idx
        mm = min(m, len(tgt))
        a = tgt[np.random.default_rng(_ATOMS_SEED).choice(len(tgt), mm, replace=False)]
        return self._Wfeat[torch.as_tensor(a, dtype=torch.long)].to(
            dtype=self.dtype, device=self.device)

    def _w_to_inst(self, W: Tensor) -> Tensor:
        """Snap env rows to the nearest TARGET-cluster instance (global index).

        Restricting to the held-out cluster keeps the observed objective the
        target task; returns GLOBAL instance indices for the parent's _Rc lookup.
        """
        self._ensure_labels()
        Wn = W.detach().to(dtype=torch.double).reshape(-1, self.d_w)
        tgt_feats = self._Wfeat[self._tgt_idx_t]                    # (|tgt|, d_w)
        d2 = ((Wn[:, None, :] - tgt_feats[None, :, :]) ** 2).sum(-1)
        local = torch.argmin(d2, dim=1)
        return self._tgt_idx_t[local]

    def true_cvar(self, X_design: Tensor, alpha: float, n_w: int = 0,
                  sobol_seed: int = 0) -> Tensor:
        """Exact alpha-CVaR over the TARGET cluster's instances of the snapped cfg."""
        self._ensure_labels()
        cfg = self._x_to_cfg(X_design).cpu().numpy()
        Rc = self._Rc_np[self._tgt_idx]                            # (|tgt|, 1000)
        n_inst = Rc.shape[0]
        k = max(1, int(np.ceil((1.0 - min(alpha, 0.99)) * n_inst)))
        out = np.empty(len(cfg), dtype=np.float64)
        for i, c in enumerate(cfg):
            out[i] = np.partition(Rc[:, c], n_inst - k)[n_inst - k:].mean()
        return torch.as_tensor(out, dtype=self.dtype, device=self.device)

    # --- expert pool (fit once, cache to JSON) -------------------------
    def _fit_one_expert(self, c: int) -> ExpertTheta:
        self._ensure_labels()
        idx = np.where(self._labels == c)[0]
        rng = np.random.default_rng(1000 + c)
        ci = rng.integers(0, self._Xcfg.shape[0], size=self._n_offline)
        wi = idx[rng.integers(0, len(idx), size=self._n_offline)]
        Rlog = np.log10(self._Rc_np + 1.0)
        Z = torch.as_tensor(np.concatenate(
            [self._Xcfg.numpy()[ci], self._Wfeat_np[wi]], axis=1), dtype=torch.double)
        y = torch.as_tensor(Rlog[wi, ci], dtype=torch.double)
        return fit_expert_theta(Z, y, self.d, name=f"cl{c}", ls_min=self._ls_min)

    def _load_or_fit_all_experts(self) -> list[ExpertTheta]:
        if self._experts_path.exists():
            raw = json.loads(self._experts_path.read_text())
            if raw.get("K") == self._K and raw.get("n_offline") == self._n_offline:
                return [ExpertTheta(name=e["name"],
                                    ls=torch.as_tensor(e["ls"], dtype=torch.double),
                                    outputscale=float(e["outputscale"]),
                                    noise=float(e["noise"]), kernel=e["kernel"])
                        for e in raw["experts"]]
        thetas = [self._fit_one_expert(c) for c in range(self._K)]
        self._save_experts(thetas)
        return thetas

    def _save_experts(self, thetas: list[ExpertTheta]) -> None:
        payload = {"K": self._K, "n_offline": self._n_offline, "d": self.d,
                   "experts": [{"name": t.name, "ls": t.ls.view(-1).tolist(),
                                "outputscale": float(t.outputscale),
                                "noise": float(t.noise), "kernel": t.kernel}
                               for t in thetas]}
        self._experts_path.write_text(json.dumps(payload, indent=2))


# --- BO-sourced expert pool (phase B) ----------------------------------------------
def _bo_cluster_snapshots(c: int, K: int, seed: int, alpha: float, n_offline: int,
                          budgets=_BO_SNAPSHOT_BUDGETS, ls_min: float = 0.0,
                          kernel: str = "matern_2.5"):
    """One rho_ucb CVaR-BO run on cluster ``c``'s own config-opt task, snapshotted at
    each budget (the transfer GP you'd have had at that iteration). Members: ``cl{c}@{b}``.
    ``kernel`` sets the per-snapshot GP family (matern-only pool vs 3-kernel A/B); the BO
    trajectory itself is kernel-independent, so a fixed ``seed`` gives the SAME data either way."""
    from ccvar_bo.core.loop import compute_oracle, run_bo   # lazy: avoid import cycle
    src = SpearClusterTransferCVaR(target=c, K=K, n_offline=n_offline, fit_experts=False)
    oracle = compute_oracle(src, alpha)
    res = run_bo(src, "rho_ucb", seed=seed + c, alpha=alpha,
                 n_init=_BO_N_INIT, n_iters=max(budgets), oracle_cache=oracle)
    Z = res.X_full.to(dtype=torch.double)
    y = res.Y_full.to(dtype=torch.double).reshape(-1)
    return [fit_expert_theta(Z[:_BO_N_INIT + b], y[:_BO_N_INIT + b], src.d,
                             name=f"cl{c}@{b}", ls_min=ls_min, kernel=kernel) for b in budgets]


def _save_cluster_experts(c, thetas, alpha, n_offline, budgets, path):
    path.write_text(json.dumps(
        {"cluster": c, "budgets": list(budgets), "alpha": alpha, "n_offline": n_offline,
         "experts": [{"name": t.name, "ls": t.ls.view(-1).tolist(),
                      "outputscale": float(t.outputscale), "noise": float(t.noise),
                      "kernel": t.kernel} for t in thetas]}, indent=2))


def build_one_cluster(c: int, K: int = _K, alpha: float = 0.7, seed: int = 0,
                      n_offline: int = _N_OFFLINE, budgets=_BO_SNAPSHOT_BUDGETS,
                      skip_existing: bool = True):
    """Build ONE cluster's BO snapshots (all budgets) -> per-cluster JSON. Parallel-safe:
    submit an array over c=0..K-1 so the K rho_ucb runs go concurrently."""
    p = _bo_cluster_json(c)
    if skip_existing and p.exists():
        print(f"cluster {c}: exists {p}"); return
    thetas = _bo_cluster_snapshots(c, K, seed, alpha, n_offline, budgets)
    _save_cluster_experts(c, thetas, alpha, n_offline, budgets, p)
    print(f"cluster {c}: {len(thetas)} snapshots (budgets {list(budgets)}) -> {p}")


def build_one_cluster_ext(c: int, K: int = _K, alpha: float = 0.7, seed: int = 0,
                          n_offline: int = _N_OFFLINE, budgets=_BO_EXT_BUDGETS,
                          skip_existing: bool = True):
    """Long-run BO snapshots (e.g. @300) -> SEPARATE per-cluster _ext.json.

    Uses the SAME seed/task as build_one_cluster, so the shared trajectory prefix is
    reproduced; the elder _spear_cluster_bo_experts_c{c}.json is NEVER overwritten.
    Cost: one rho_ucb run to max(budgets) iters per source cluster (heavy -> cluster array)."""
    p = _bo_cluster_json_ext(c)
    if skip_existing and p.exists():
        print(f"cluster {c} ext: exists {p}"); return
    thetas = _bo_cluster_snapshots(c, K, seed, alpha, n_offline, budgets)
    _save_cluster_experts(c, thetas, alpha, n_offline, budgets, p)
    print(f"cluster {c} ext: {len(thetas)} snapshots (budgets {list(budgets)}) -> {p}")


def build_one_cluster_k3(c: int, K: int = _K, alpha: float = 0.7, seed: int = 0,
                         n_offline: int = _N_OFFLINE, budgets=_BO_K3_BUDGETS,
                         skip_existing: bool = True):
    """3-KERNEL pool build for ONE cluster -> SEPARATE _k3.json (matern-only files untouched).

    Same rho_ucb trajectory as build_one_cluster (identical seed/task), but every snapshot GP
    is fit with cluster ``c``'s ASSIGNED kernel ``_BO_POOL_KERNELS[c % 3]`` (matern_1.5 / matern_2.5
    / rbf, round-robin by cluster index). ONE run to max(budgets)=300 covers ALL budgets, so this
    file holds @30..@300 under the single assigned kernel. Parallel-safe: array over c=0..K-1."""
    p = _bo_cluster_json_k3(c)
    if skip_existing and p.exists():
        print(f"cluster {c} k3: exists {p}"); return
    kern = _BO_POOL_KERNELS[c % len(_BO_POOL_KERNELS)]
    thetas = _bo_cluster_snapshots(c, K, seed, alpha, n_offline, budgets, kernel=kern)
    _save_cluster_experts(c, thetas, alpha, n_offline, budgets, p)
    print(f"cluster {c} k3: {len(thetas)} snapshots kernel={kern} (budgets {list(budgets)}) -> {p}")


def build_bo_cluster_experts(K: int = _K, **kw):
    """Serial local build (all clusters). Cluster jobs prefer build_one_cluster (parallel)."""
    for c in range(K):
        build_one_cluster(c, K=K, **kw)


def _load_bo_source_experts(target: int, K: int, budget: int,
                            kernels3: bool = False) -> list[ExpertTheta]:
    """Load per-cluster BO files for the SOURCE clusters (!=target) at ``budget``.
    ``kernels3`` reads the 3-kernel _k3.json pool (all budgets in one file); otherwise the
    matern-only elder (@30/60/90/120) + _ext (@200/300) files, with a monolithic fallback."""
    def _mk(e):
        return ExpertTheta(name=e["name"], ls=torch.as_tensor(e["ls"], dtype=torch.double),
                           outputscale=float(e["outputscale"]), noise=float(e["noise"]),
                           kernel=e["kernel"])
    out, missing = [], []
    for c in range(K):
        if c == target:
            continue
        want = f"cl{c}@{budget}"
        # k3: single _k3.json holds every budget; matern: elder @30/60/90/120 + _ext @200/300.
        paths = ((_bo_cluster_json_k3(c),) if kernels3
                 else (_bo_cluster_json(c), _bo_cluster_json_ext(c)))
        found = []
        for p in paths:
            if p.exists():
                found += [_mk(e) for e in json.loads(p.read_text())["experts"]
                          if e["name"] == want]
        if found:
            out.append(found[0])            # one expert per source cluster
        else:
            missing.append(c)
    if missing and not kernels3 and _BO_EXPERTS_JSON.exists():   # monolithic fallback (matern only)
        raw = json.loads(_BO_EXPERTS_JSON.read_text())
        want = {f"cl{c}@{budget}" for c in missing}
        out += [_mk(e) for e in raw["experts"] if e["name"] in want]
    elif missing:
        flag = "--build-bo-cluster-k3" if kernels3 else "--build-bo-cluster"
        miss_p = _bo_cluster_json_k3(missing[0]) if kernels3 else _bo_cluster_json(missing[0])
        raise FileNotFoundError(
            f"BO-sourced spear experts missing for clusters {missing} (e.g. {miss_p})."
            f"\nPre-build: python -m ccvar_bo.problems.spear_cluster_transfer {flag} <c>")
    return out


if __name__ == "__main__":  # build + cache the expert pools once (pullable artifacts)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-experts", action="store_true", help="uniform offline pool")
    ap.add_argument("--build-bo-experts", action="store_true", help="BO pool, ALL clusters (serial)")
    ap.add_argument("--build-bo-cluster", type=int, default=None, help="BO pool, ONE cluster (parallel array)")
    ap.add_argument("--build-bo-cluster-ext", type=int, default=None,
                    help="LONG-RUN BO pool (@300), ONE cluster -> _ext.json (elder fits untouched)")
    ap.add_argument("--build-bo-cluster-k3", type=int, default=None,
                    help="3-KERNEL BO pool (@30..300), ONE cluster -> _k3.json (matern files untouched)")
    a = ap.parse_args()
    if a.build_bo_cluster_k3 is not None:
        build_one_cluster_k3(a.build_bo_cluster_k3)
    elif a.build_bo_cluster_ext is not None:
        build_one_cluster_ext(a.build_bo_cluster_ext)
    elif a.build_bo_cluster is not None:
        build_one_cluster(a.build_bo_cluster)
    elif a.build_bo_experts:
        build_bo_cluster_experts()
        print(f"cached per-cluster BO pools -> {_bo_cluster_json(0).parent}/_spear_cluster_bo_experts_c*.json")
    else:
        p = SpearClusterTransferCVaR(target=0, fit_experts=True)
        ellw = np.array([t.ls.view(-1)[26:].numpy() for t in p._load_or_fit_all_experts()])
        print(f"cached {p._K} uniform experts -> {p._experts_path}")
        print("ell_w per-dim spread (max/min):",
              np.round(ellw.max(0) / np.clip(ellw.min(0), 1e-9, None), 2))
