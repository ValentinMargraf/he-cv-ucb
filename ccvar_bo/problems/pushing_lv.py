"""Paper-faithful robot-pushing CVaR (Nguyen et al. NeurIPS-2021).

A SINGLE robot at location (rx, ry) pushes ONE object toward a fixed goal for
duration tp. Design x = (rx, ry, tp); the CVaR environment w = a 2-D perturbation
of the specified robot location (the paper's Gaussian-weighted location noise).

Built as a single-robot restriction of the vendored two-robot Box2D
``simulate_push`` via its ``single=True`` mode: object-2 and robot-2 are made
Box2D sensors (collision-transparent), so object-1 cannot domino into object-2
and robot-1 cannot overlap it, and the reward is object-1-only. (Merely zeroing
robot-2's velocity/steps is NOT sufficient -- object-1's own push can still
collide into object-2, corrupting both the reward and object-1's trajectory;
see ``single=True`` in ``ccvar_bo.problems._vendor.push.sim.simulate_push``.)
This keeps ONE evaluation path (``_push_losses``) shared by ``_eval_joint``,
the dense oracle, and the offline expert fits.

d_x = 3 (design), d_w = 2 (location perturbation). All inputs lie in [0, 1].
See docs/superpowers/specs/2026-07-20-yacht-pushinglv-transfer-comparability-design.md.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ccvar_bo.problems.base import CVaRProblem
from ccvar_bo.problems._transfer import ExpertTheta, fit_expert_theta
from ccvar_bo.problems._vendor.push.sim import _SXY, rotate_goals, simulate_push

FIXED_DENSITY = 0.1   # both objects at a fixed mid-range mass (no mass tail)

_LV_SPEED = 5.0  # fixed native push speed; robot drives from its location toward the object
_KERNELS = ("matern_1.5", "matern_2.5", "rbf")  # round-robin by source index
_OFFLINE_SEED = 20260720
_HARD_SEED = 20260722   # deterministic seed base for the severe (hard) expert pool
_EXPERTS_JSON = Path(__file__).with_name("_pushing_lv_experts.json")
_DEFAULT_MAX_TRUE_CVAR_N_W = 4000  # push CVaR over the 2-D truncnorm converges by ~2000

# --- BO-sourced pool (mirror push_goal/spear/reactor) ----------------------------
# Offline Sobol space-filling experts recover each goal's GLOBAL smoothness; to
# match the transfer methodology (and the yacht_tr fix) each source goal instead
# gets a real rho_ucb campaign whose fitted GP is snapshotted at each budget --
# trajectory data concentrates near the source optimum, resolving lengthscales.
_BO_POOL_KERNELS = ("matern_1.5", "matern_2.5", "rbf")   # source idx -> [c % 3]
_BO_SNAPSHOT_BUDGETS = (30, 60, 120)
_BO_N_INIT = 10
_BO_SEED = 11
_BO_EXPERTS_DIR = Path(__file__).parent / "pushing_lv_bo_experts"


class PushingLVCVaR(CVaRProblem):
    """Paper's 3-D-design robot push with a 2-D location-perturbation w."""

    name = "pushing_lv"
    # Paper's Gaussian location-weight exp(-W^2/0.4^2) on the normalized [0,1] env
    # coordinate (matches push_hd/push_perturb's env law).
    env_truncnorm = (0.5, 0.141)
    _perturb_mag: float = 1.0  # paper Wx, Wy in [-1, 1]
    _goal1 = None              # set by subclass/target; None -> sim's default goal
    _goal2 = None

    oracle_n_design: int = 512
    oracle_n_jobs: int = 8
    add_hedge_members: bool = False
    MAX_TRUE_CVAR_N_W: int = _DEFAULT_MAX_TRUE_CVAR_N_W

    def __init__(self, target: int = 0, K: int = 8, arc: float = 0.6,
                 n_offline: int = 256, fit_experts: bool = True,
                 ls_min: float = 0.0, experts_path: str | None = None,
                 expert_source: str = "offline", bo_experts_dir: str | None = None,
                 bo_expert_budgets: tuple = (120,),  # iter-132 model only; @30/@60 undertrained
                 bo_n_sources: int | None = None,
                 hard_experts_path: str | None = None, hard_n_good: int = 2,
                 hard_n_bad: int = 6, hard_narrow_delta: float = 0.15,
                 hard_ls_w_clamp: float = 2.0, **kwargs) -> None:
        self._target = int(target)
        self._K = int(K)
        self._arc = float(arc)
        self._n_offline = int(n_offline)
        self._ls_min = float(ls_min)
        self._experts_path = Path(experts_path) if experts_path else _EXPERTS_JSON
        self._expert_source = str(expert_source)
        self._bo_experts_dir = Path(bo_experts_dir) if bo_experts_dir \
            else _BO_EXPERTS_DIR
        self._bo_expert_budgets = tuple(int(b) for b in bo_expert_budgets)
        self._bo_n_sources = int(bo_n_sources) if bo_n_sources is not None \
            else int(K)
        self._hard_experts_path = Path(hard_experts_path) if hard_experts_path \
            else Path(__file__).with_name("_pushing_lv_hard_experts.json")
        self._hard_n_good = int(hard_n_good)
        self._hard_n_bad = int(hard_n_bad)
        self._hard_narrow_delta = float(hard_narrow_delta)
        self._hard_ls_w_clamp = float(hard_ls_w_clamp)
        # Target goal = the paper's fixed goal (angle 0). Source goals = K rotations
        # over [-arc, arc]; with K even none coincides with the target.
        self._source_angles = np.linspace(-self._arc, self._arc, self._K)
        # Leave-one-goal-out requires that no SOURCE goal coincides with the
        # fixed target (angle 0). linspace(-arc, arc, K) hits 0 exactly for ODD K,
        # which would silently leak the target into the sources.
        if np.any(np.isclose(self._source_angles, 0.0)):
            raise ValueError(
                f"K={self._K} places a source goal at the target angle 0; "
                "use an even K so the sources exclude the fixed target goal.")
        # Target goal is FIXED at angle 0 (the paper's goal); `target` only names
        # the oracle cache key below -- unlike push_goal_transfer, it does NOT
        # index into the source-angle array (self._source_angles).
        self._goal1, self._goal2 = rotate_goals(0.0)
        super().__init__(**kwargs)
        # Oracle depends only on (target goal, alpha) -> disk-cache it (mirrors
        # push_goal_tr); without this the 512x4000 Box2D scan re-runs per task.
        self.cache_oracle = True
        self.oracle_cache_key = f"pushing_lv_t{self._target}"
        self.expert_thetas: list[ExpertTheta] = []
        if fit_experts:
            if self._expert_source == "bo":
                self.expert_thetas = self._load_bo_source_experts()
            elif self._expert_source == "hard":
                self.expert_thetas = self._load_or_fit_hard_experts()
            else:
                self.expert_thetas = self._load_or_fit_experts()

    def _load_bo_source_experts(self) -> list[ExpertTheta]:
        """Pool = every source goal's BO snapshots (target is the separate fixed
        angle-0 goal, so no leave-out), keeping only the requested budgets. One
        JSON per source; missing a file is fatal -- run build_pushing_lv_bo_experts."""
        keep = set(self._bo_expert_budgets)
        pool: list[ExpertTheta] = []
        for s in range(self._bo_n_sources):
            path = self._bo_experts_dir / f"pushing_lv_bo_src{s}.json"
            if not path.exists():
                raise FileNotFoundError(
                    f"BO expert cache missing for pushing_lv source {s}: {path}. "
                    f"Run build_pushing_lv_bo_experts first.")
            raw = json.loads(path.read_text())
            for e in raw["experts"]:
                if int(e["name"].split("@")[1]) not in keep:
                    continue
                pool.append(ExpertTheta(
                    name=e["name"], ls=torch.as_tensor(e["ls"], dtype=torch.double),
                    outputscale=float(e["outputscale"]), noise=float(e["noise"]),
                    kernel=e["kernel"]))
        return pool

    def _fit_expert_regime(self, *, seed, kernel, w_lo, w_hi, ls_w_clamp, name):
        """One target-goal expert fit on n_offline Sobol (x, w) samples whose
        ENV coordinates are restricted to [w_lo, w_hi]. If ls_w_clamp is not
        None, overwrite the fitted w-lengthscales (the last d_w entries) with it,
        forcing an oversmoothed, confidently-benign tail."""
        eng = torch.quasirandom.SobolEngine(
            dimension=self.d, scramble=True, seed=seed)
        Z = eng.draw(self._n_offline).to(dtype=torch.double).clone()
        Z[:, self.d_x:] = w_lo + Z[:, self.d_x:] * (w_hi - w_lo)   # restrict env
        y = self._push_losses(Z, self._goal1, self._goal2).to(
            dtype=torch.double).reshape(-1)
        e = fit_expert_theta(Z, y, self.d, name=name, ls_min=self._ls_min,
                             kernel=kernel)
        if ls_w_clamp is not None:
            ls = e.ls.clone()
            ls[self.d_x:] = float(ls_w_clamp)
            e.ls = ls
        return e

    def _load_or_fit_hard_experts(self) -> list[ExpertTheta]:
        """Severe pool: hard_n_good tail-resolving experts (full env range) +
        hard_n_bad confidently-benign experts (narrow central range, w-lengthscale
        clamped). Cached to _hard_experts_path, keyed on the regime parameters."""
        path = self._hard_experts_path
        if path is not None and path.exists():
            raw = json.loads(path.read_text())
            if raw.get("n_offline") == self._n_offline \
                    and raw.get("n_good") == self._hard_n_good \
                    and raw.get("n_bad") == self._hard_n_bad \
                    and math.isclose(raw.get("delta", -1.0), self._hard_narrow_delta, rel_tol=1e-9) \
                    and math.isclose(raw.get("ls_w_clamp", -1.0), self._hard_ls_w_clamp, rel_tol=1e-9):
                return [ExpertTheta(
                    name=e["name"], ls=torch.as_tensor(e["ls"], dtype=torch.double),
                    outputscale=float(e["outputscale"]), noise=float(e["noise"]),
                    kernel=e["kernel"]) for e in raw["experts"]]
        good_kernels = ("matern_2.5", "rbf", "matern_1.5")
        bad_kernels = ("matern_1.5", "matern_2.5", "rbf")
        experts: list[ExpertTheta] = []
        for i in range(self._hard_n_good):
            experts.append(self._fit_expert_regime(
                seed=_HARD_SEED + i, kernel=good_kernels[i % len(good_kernels)],
                w_lo=0.0, w_hi=1.0, ls_w_clamp=None, name=f"good{i}"))
        d = self._hard_narrow_delta
        for j in range(self._hard_n_bad):
            experts.append(self._fit_expert_regime(
                seed=_HARD_SEED + 100 + j, kernel=bad_kernels[j % len(bad_kernels)],
                w_lo=0.5 - d, w_hi=0.5 + d, ls_w_clamp=self._hard_ls_w_clamp,
                name=f"bad{j}"))
        if path is not None:
            path.write_text(json.dumps({
                "n_offline": self._n_offline, "n_good": self._hard_n_good,
                "n_bad": self._hard_n_bad, "delta": self._hard_narrow_delta,
                "ls_w_clamp": self._hard_ls_w_clamp,
                "experts": [{"name": e.name, "ls": e.ls.tolist(),
                             "outputscale": e.outputscale, "noise": e.noise,
                             "kernel": e.kernel} for e in experts]}))
        return experts

    def true_cvar(self, X_design, alpha, n_w=100_000, sobol_seed=12345):
        return super().true_cvar(
            X_design, alpha, n_w=min(int(n_w), self.MAX_TRUE_CVAR_N_W),
            sobol_seed=sobol_seed)

    def _fit_one_expert(self, k: int) -> ExpertTheta:
        """One source expert = a GP fit on n_offline space-filling (x, w) samples
        scored at source goal k (a rotated goal). ell_w reflects goal k's own
        sensitivity to the location perturbation (the transfer signal)."""
        g1, g2 = rotate_goals(float(self._source_angles[k]))
        eng = torch.quasirandom.SobolEngine(
            dimension=self.d, scramble=True, seed=_OFFLINE_SEED + k)
        Z = eng.draw(self._n_offline).to(dtype=torch.double)
        y = self._push_losses(Z, g1, g2).to(dtype=torch.double).reshape(-1)
        return fit_expert_theta(
            Z, y, self.d, name=f"goal{k}", ls_min=self._ls_min, kernel=_KERNELS[k % 3])

    def _load_or_fit_experts(self) -> list[ExpertTheta]:
        if self._experts_path.exists():
            raw = json.loads(self._experts_path.read_text())
            if raw.get("K") == self._K and raw.get("n_offline") == self._n_offline \
                    and math.isclose(raw.get("arc", -1.0), self._arc, rel_tol=1e-9) \
                    and math.isclose(raw.get("ls_min", -2.0), self._ls_min, rel_tol=1e-9):
                return [ExpertTheta(
                    name=e["name"], ls=torch.as_tensor(e["ls"], dtype=torch.double),
                    outputscale=float(e["outputscale"]), noise=float(e["noise"]),
                    kernel=e["kernel"]) for e in raw["experts"]]
        experts = [self._fit_one_expert(k) for k in range(self._K)]
        self._experts_path.write_text(json.dumps({
            "K": self._K, "n_offline": self._n_offline, "arc": self._arc,
            "ls_min": self._ls_min,
            "experts": [{"name": e.name, "ls": e.ls.tolist(),
                         "outputscale": e.outputscale, "noise": e.noise,
                         "kernel": e.kernel} for e in experts]}))
        return experts

    def _bounds_design(self) -> Tensor:
        return torch.stack([torch.zeros(3), torch.ones(3)])

    def _bounds_env(self) -> Tensor:
        return torch.stack([torch.zeros(2), torch.ones(2)])

    def _eval_joint(self, X_joint: Tensor) -> Tensor:
        return self._push_losses(X_joint, self._goal1, self._goal2)

    def _push_losses(self, X_joint: Tensor, goal1, goal2) -> Tensor:
        """Single-robot push loss with explicit goals (goal1/goal2 may be None ->
        sim defaults). Shared by _eval_joint, the oracle, and offline expert fits."""
        X_joint = X_joint.to(dtype=torch.double)
        x01 = X_joint[..., :3]
        w01 = X_joint[..., 3:5]
        rx = x01[..., 0] * 10.0 - 5.0          # [-5, 5]
        ry = x01[..., 1] * 10.0 - 5.0          # [-5, 5]
        tp = 1.0 + x01[..., 2] * 29.0          # [1, 30] duration (-> simu_steps=int(tp*10))
        offset = (w01 - 0.5) * 2.0 * self._perturb_mag  # (..., 2) in [-MAG, MAG]
        rxp = rx + offset[..., 0]
        ryp = ry + offset[..., 1]
        # Velocity: fixed-speed drive from the (perturbed) robot location toward the
        # object-1 start _SXY (the faithful "push toward the object" motion).
        sx, sy = float(_SXY[0]), float(_SXY[1])
        dirx = sx - rxp
        diry = sy - ryp
        norm = torch.sqrt(dirx * dirx + diry * diry).clamp_min(1e-6)
        xvel = dirx / norm * _LV_SPEED
        yvel = diry / norm * _LV_SPEED

        rxp_f = rxp.reshape(-1)
        ryp_f = ryp.reshape(-1)
        xvel_f = xvel.reshape(-1)
        yvel_f = yvel.reshape(-1)
        tp_f = tp.reshape(-1)
        n = rxp_f.shape[0]
        out = torch.empty(n, dtype=torch.double, device=X_joint.device)
        for i in range(n):
            params = [
                float(rxp_f[i]), float(ryp_f[i]), float(xvel_f[i]), float(yvel_f[i]),
                float(tp_f[i]), 0.0,          # robot1: (rx, ry, xvel, yvel, tp, angle)
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # robot2 params unused (single=True makes it a
                0.0, 0.0,                      # collision-transparent sensor); torques
            ]
            out[i] = simulate_push(
                params, FIXED_DENSITY, FIXED_DENSITY, seed=0,
                goal1=goal1, goal2=goal2, single=True)
        return out.reshape(X_joint.shape[:-1])


class PushingLVSourceCVaR(PushingLVCVaR):
    """A pushing_lv SOURCE task: truth evaluated at a ROTATED source goal
    (``source_idx`` into the K rotation grid) instead of the fixed angle-0 target.
    Used only to BO-source transfer experts; its oracle is per-source-goal."""

    name = "pushing_lv_src"

    def __init__(self, source_idx: int = 0, K: int = 8, arc: float = 0.6,
                 **kwargs) -> None:
        kwargs.setdefault("fit_experts", False)
        super().__init__(target=0, K=K, arc=arc, **kwargs)
        self._source_idx = int(source_idx)
        angle = float(self._source_angles[self._source_idx])
        self._goal1, self._goal2 = rotate_goals(angle)
        self.oracle_cache_key = f"pushing_lv_src{self._source_idx}"

    def _bo_source_snapshots(self, seed, alpha, budgets, n_init, oracle, kernel,
                             ls_min, acqf_options=None):
        """Run ONE rho_ucb campaign on this source goal's own CVaR and snapshot the
        fitted GP at each budget. Mirrors push_goal/reactor ``_bo_source_snapshots``."""
        from ccvar_bo.core.loop import run_bo
        res = run_bo(self, "rho_ucb", seed=seed, alpha=alpha, n_init=n_init,
                     n_iters=max(budgets), oracle_cache=oracle,
                     acqf_options=acqf_options)
        Z = res.X_full.to(dtype=torch.double)
        y = res.Y_full.to(dtype=torch.double).reshape(-1)
        out: list[ExpertTheta] = []
        for b in budgets:
            n = n_init + int(b)
            out.append(fit_expert_theta(
                Z[:n], y[:n], self.d, name=f"src{self._source_idx}@{b}",
                ls_min=ls_min, kernel=kernel))
        return out


def build_pushing_lv_bo_experts(source_idx: int, K: int = 8, arc: float = 0.6,
                                alpha: float = 0.7, budgets=_BO_SNAPSHOT_BUDGETS,
                                n_init: int = _BO_N_INIT, seed: int = _BO_SEED,
                                ls_min: float = 0.0, bo_experts_dir: str | None = None,
                                save: bool = True, skip_existing: bool = True,
                                oracle: dict | None = None,
                                oracle_n_design: int = 512, oracle_n_w: int = 4000,
                                acqf_options: dict | None = None) -> list[ExpertTheta]:
    """Build ONE source goal's BO-sourced experts (all budgets, one round-robin
    kernel) and cache to a per-source JSON. Runs a single rho_ucb campaign on the
    source goal's own CVaR at ``alpha`` (=bot_alpha; 0.7 = recipe_alpha 0.3,
    matching pushing_lv_tr). Parallel-buildable. Mirrors
    push_goal.build_bo_goal_experts."""
    from ccvar_bo.core.loop import compute_oracle
    base_dir = Path(bo_experts_dir) if bo_experts_dir else _BO_EXPERTS_DIR
    path = base_dir / f"pushing_lv_bo_src{source_idx}.json"
    kernel = _BO_POOL_KERNELS[source_idx % len(_BO_POOL_KERNELS)]
    if skip_existing and path.exists():
        raw = json.loads(path.read_text())
        if raw.get("experts"):
            return [ExpertTheta(
                name=e["name"], ls=torch.as_tensor(e["ls"], dtype=torch.double),
                outputscale=float(e["outputscale"]), noise=float(e["noise"]),
                kernel=e["kernel"]) for e in raw["experts"]]
    src = PushingLVSourceCVaR(source_idx=source_idx, K=K, arc=arc)
    if oracle is None:
        oracle = compute_oracle(src, alpha, sobol_n_design=oracle_n_design,
                                dense_n_w=oracle_n_w)
    thetas = src._bo_source_snapshots(
        seed=seed + source_idx, alpha=alpha, budgets=budgets, n_init=n_init,
        oracle=oracle, kernel=kernel, ls_min=ls_min, acqf_options=acqf_options)
    if save:
        base_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "source_idx": source_idx, "alpha": float(alpha),
            "arc": float(arc), "budgets": list(budgets), "kernel": kernel,
            "experts": [{"name": t.name, "ls": t.ls.view(-1).tolist(),
                         "outputscale": float(t.outputscale),
                         "noise": float(t.noise), "kernel": t.kernel}
                        for t in thetas]}, indent=2))
    return thetas
