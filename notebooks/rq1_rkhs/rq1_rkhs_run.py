"""RQ1 (camera-ready): theory-faithful realizable experiment for Theorem 3.

Every assumption of Theorem 3 is satisfied *by construction* and every constant is the
theoretical one:

* Domain: discrete grid X x W = {0,..,1}^NX x {0,..,1}^NW; P_W uniform on the W atoms.
  All argmins / argmaxes / CVaRs are therefore exact (no inner optimiser).
* Kernel: Matern-5/2, outputscale 1  =>  k_theta <= 1 for every candidate.
* Truth: f = sum_i a_i k*(., z_i)  (finite kernel expansion) => f in H_{k*} with
  ||f||_{k*} = sqrt(a^T K_zz a) = B exactly (we rescale a to hit B).
* Noise: Gaussian, sigma_eps known; GP regulariser lambda = sigma_eps^2.
* beta_t^theta = B + sqrt(2 (gamma_{t-1}^theta + 1 + ln(2/delta)))  (coefficient
  sigma_eps/sqrt(lambda) = 1), where gamma_t^theta is an UPPER bound on the maximum
  information gain over the domain: greedy value / (1 - 1/e)  (submodularity).
* xi_t = 2 sigma_eps^2 log(4 |Theta| pi^2 t^2 / (3 delta))           (Theorem 3).
* HE-CV-UCB exactly as Algorithm 1: joint (x, theta) optimism, pessimistic vartheta,
  lacing w_t = argmax_w [u^vartheta - l^theta], two-sided elimination, recommendation
  argmin over QUERIED designs of max_{theta in Theta_T} CVaR[mu_T^theta].

Runners: HE-CV-UCB on the pool; oracle CV-UCB (theta* known); CV-UCB on each
misspecified candidate alone.  Each runner under two calibrations:
  'theory'  : beta_t, xi_t as above
  'beta3'   : constant beta = 3 (the practical setting of Sec. Experiments), xi_t theory.

Logged per iteration: instantaneous regret of the queried design r_t, simple regret of
the recommendation, surviving set, beta_t.

Usage:  python rq1_rkhs_run.py [--seeds 10] [--T 100] [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- configuration
ELL_X = 0.20
ELL_W_STAR = 0.20
THETA_W = [0.20, 2.0, 8.0]          # candidate ell_w; index 0 is the valid one (theta*)
ORACLE = 0
# B (certified RKHS norm bound) is set after the truth is built, see build_truth()
N_ANCHORS = 10
ANCHOR_SEED = 99
SIGMA_EPS = 1e-3                    # noise std (variance 1e-6, as stated in rebuttal)
DELTA = 0.1
ALPHA_TAIL = 0.10                   # worst 10% of outcomes  (paper convention alpha = 0.9)
NX, NW = 101, 101
N0 = 8
OUT = Path(__file__).resolve().parent / "results"


# ---------------------------------------------------------------- kernel helpers
def matern52(A: np.ndarray, Bm: np.ndarray, ell: np.ndarray) -> np.ndarray:
    d = (A[:, None, :] - Bm[None, :, :]) / ell
    r = np.sqrt(np.clip((d ** 2).sum(-1), 0.0, None))
    s5r = math.sqrt(5.0) * r
    return (1.0 + s5r + 5.0 / 3.0 * r ** 2) * np.exp(-s5r)


xg = np.linspace(0.0, 1.0, NX)
wg = np.linspace(0.0, 1.0, NW)
GX, GW = np.meshgrid(xg, wg, indexing="ij")
GRID = np.stack([GX.ravel(), GW.ravel()], -1)           # (NX*NW, 2), index = ix*NW + iw
KCV = int(math.ceil(ALPHA_TAIL * NW))


def ell_of(j: int) -> np.ndarray:
    return np.array([ELL_X, THETA_W[j]])


def cvar_rows(V: np.ndarray) -> np.ndarray:
    """Upper-tail CVaR over the W atoms along the last axis (loss minimisation)."""
    return np.sort(V, axis=-1)[..., -KCV:].mean(-1)


# ---------------------------------------------------------------- truth
def design_g(x, w):
    """Figure-1-style design: mean-optimal bowl at x=0.3 with a w-localised tail bump
    (w ~ 0.85) over the same designs, so the CVaR optimum moves to x ~ 0.6."""
    return (2.0 * (x - 0.3) ** 2 + 0.15 * np.sin(3.0 * w)
            + 1.0 * np.exp(-(w - 0.85) ** 2 / (2 * 0.06 ** 2)) * np.exp(-(x - 0.3) ** 2 / (2 * 0.15 ** 2)))


def build_truth():
    """f = K(., Z) K_ZZ^{-1} g(Z): kernel interpolant of design_g on a 15x15 anchor grid.

    Finite expansion in k*  =>  f in H_{k*},  ||f||_{k*} = sqrt(g_Z^T K_ZZ^{-1} g_Z)  (exact).
    """
    za = np.linspace(0.0, 1.0, 15)
    ZX, ZW = np.meshgrid(za, za, indexing="ij")
    Z = np.stack([ZX.ravel(), ZW.ravel()], -1)
    Kzz = matern52(Z, Z, ell_of(ORACLE)) + 1e-10 * np.eye(len(Z))
    gz = design_g(Z[:, 0], Z[:, 1])
    a = np.linalg.solve(Kzz, gz)
    norm = math.sqrt(a @ (Kzz - 1e-10 * np.eye(len(Z))) @ a)
    F = (matern52(GRID, Z, ell_of(ORACLE)) @ a).reshape(NX, NW)
    return Z, a, norm, F


def norm_lower_bound(j: int) -> float:
    """Lower bound on ||f||_{k_j}: norm of the min-norm k_j-interpolant of f on the anchors."""
    Kj = matern52(Z_ANCH, Z_ANCH, ell_of(j)) + 1e-10 * np.eye(len(Z_ANCH))
    fz = matern52(Z_ANCH, Z_ANCH, ell_of(ORACLE)) @ A_ANCH
    return math.sqrt(fz @ np.linalg.solve(Kj, fz))


Z_ANCH, A_ANCH, NORM, FTRUE = build_truth()
B = math.ceil(NORM * 100) / 100           # certified bound used by the algorithm (>= ||f||)
CV_TRUE = cvar_rows(FTRUE)                 # (NX,)
CV_OPT = float(CV_TRUE.min())
CV_RANGE = float(CV_TRUE.max() - CV_TRUE.min())


# ---------------------------------------------------------------- max information gain
def greedy_gamma(j: int, tmax: int) -> np.ndarray:
    """Upper bound on gamma_t (max info gain over the grid) for t = 0..tmax.

    Greedy maximisation of the monotone submodular F(A) = 1/2 logdet(I + s^-2 K_A)
    attains >= (1 - 1/e) of the optimum, hence greedy / (1 - 1/e) >= gamma_t.
    """
    s2 = SIGMA_EPS ** 2
    var = np.ones(GRID.shape[0])                      # prior variance (k <= 1, =1 on diag)
    V = np.zeros((0, GRID.shape[0]))                  # rows: L^{-1} k(A, grid)
    picked = []
    g = [0.0]
    for _ in range(tmax):
        i = int(np.argmax(var))
        picked.append(i)
        g.append(g[-1] + 0.5 * math.log1p(var[i] / s2))
        # rank-1 update of posterior (noisy) variance
        kcol = matern52(GRID, GRID[i:i + 1], ell_of(j))[:, 0]
        c = kcol - V.T @ V[:, i] if V.shape[0] else kcol.copy()
        c = c / math.sqrt(var[i] + s2)
        V = np.vstack([V, c[None, :]])
        var = np.clip(var - c ** 2, 0.0, None)
    return np.array(g) / (1.0 - 1.0 / math.e)


# ---------------------------------------------------------------- GP posterior
class GP:
    def __init__(self, j: int, X: np.ndarray, y: np.ndarray):
        self.j = j
        ell = ell_of(j)
        K = matern52(X, X, ell) + SIGMA_EPS ** 2 * np.eye(len(X))
        L = np.linalg.cholesky(K)
        Ks = matern52(GRID, X, ell)                      # (G, n)
        Vs = np.linalg.solve(L, Ks.T)                    # (n, G)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
        self.mu = (Ks @ alpha).reshape(NX, NW)
        self.sd = np.sqrt(np.clip(1.0 - (Vs ** 2).sum(0), 1e-30, None)).reshape(NX, NW)


# ---------------------------------------------------------------- runners
def init_data(seed: int):
    rng = np.random.default_rng(1000 + seed)
    ix = rng.integers(0, NX, N0)
    iw = rng.integers(0, NW, N0)
    X = np.stack([xg[ix], wg[iw]], -1)
    y = FTRUE[ix, iw] + SIGMA_EPS * rng.standard_normal(N0)
    return X, y, rng


def run(seed: int, pool: list[int], T: int, calib: str, gam: dict[int, np.ndarray]):
    """HE-CV-UCB on `pool` (len 1 => plain CV-UCB on that candidate)."""
    X, y, rng = init_data(seed)
    alive = list(pool)
    m = len(pool)
    S = {j: {"eta": [], "bud": []} for j in pool}      # optimistic side
    Sh = {j: {"eta": [], "bud": []} for j in pool}     # pessimistic side
    queried_ix = []
    r_inst, r_simple, alive_hist, beta_hist, elim = [], [], [], [], []

    for t in range(1, T + 1):
        n = len(X)
        gps = {j: GP(j, X, y) for j in alive}
        if calib == "theory":
            beta = {j: B + math.sqrt(2.0 * (gam[j][n] + 1.0 + math.log(2.0 / DELTA)))
                    for j in alive}
        else:
            beta = {j: 3.0 for j in alive}
        xi_t = 2.0 * SIGMA_EPS ** 2 * math.log(4.0 * m * math.pi ** 2 * t ** 2 / (3.0 * DELTA))

        lo = {j: gps[j].mu - beta[j] * gps[j].sd for j in alive}
        up = {j: gps[j].mu + beta[j] * gps[j].sd for j in alive}
        cl = {j: cvar_rows(lo[j]) for j in alive}      # (NX,)
        cu = {j: cvar_rows(up[j]) for j in alive}

        # doubly-optimistic (x_t, theta_t)
        th = min(alive, key=lambda j: cl[j].min())
        ix = int(cl[th].argmin())
        # pessimistic vartheta_t at x_t
        vth = max(alive, key=lambda j: cu[j][ix])
        # lacing value: argmax_w u^vth - l^th
        iw = int(np.argmax(up[vth][ix] - lo[th][ix]))

        yt = FTRUE[ix, iw] + SIGMA_EPS * rng.standard_normal()
        S[th]["eta"].append(yt - gps[th].mu[ix, iw])
        S[th]["bud"].append(beta[th] * gps[th].sd[ix, iw])
        Sh[vth]["eta"].append(yt - gps[vth].mu[ix, iw])
        Sh[vth]["bud"].append(beta[vth] * gps[vth].sd[ix, iw])

        X = np.vstack([X, [xg[ix], wg[iw]]])
        y = np.append(y, yt)
        queried_ix.append(ix)
        r_inst.append(CV_TRUE[ix] - CV_OPT)

        def fires(rec):
            k = len(rec["eta"])
            return k > 0 and abs(sum(rec["eta"])) > math.sqrt(xi_t * k) + sum(rec["bud"])

        to_remove = set()
        if len(alive) > 1 and fires(S[th]):
            to_remove.add(th); elim.append((t, THETA_W[th], "optimistic"))
        if len(alive) > 1 and fires(Sh[vth]):
            to_remove.add(vth); elim.append((t, THETA_W[vth], "pessimistic"))
        for j in to_remove:
            if len(alive) > 1:
                alive.remove(j)

        # recommendation: argmin over queried designs of worst-case posterior-mean CVaR
        gps2 = {j: GP(j, X, y) for j in alive}
        qx = np.unique(queried_ix)
        worst = np.max(np.stack([cvar_rows(gps2[j].mu[qx]) for j in alive]), 0)
        xhat = int(qx[np.argmin(worst)])
        r_simple.append(CV_TRUE[xhat] - CV_OPT)
        alive_hist.append([THETA_W[j] for j in alive])
        beta_hist.append({THETA_W[j]: beta[j] for j in beta})

    return dict(r_inst=np.array(r_inst), r_simple=np.array(r_simple),
                alive=alive_hist, beta=beta_hist, elim=elim)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--quick", action="store_true", help="1 seed, T=20 smoke test")
    a = ap.parse_args()
    seeds = [0] if a.quick else list(range(a.seeds))
    T = 20 if a.quick else a.T

    print(f"truth: ||f||_k* = {NORM:.6f} (B={B}), f in [{FTRUE.min():.3f},{FTRUE.max():.3f}], "
          f"CVaR* = {CV_OPT:.4f} at x={xg[CV_TRUE.argmin()]:.2f}, CVaR range = {CV_RANGE:.4f}, "
          f"mean-opt x={xg[FTRUE.mean(1).argmin()]:.2f}")
    NLB = {THETA_W[j]: norm_lower_bound(j) for j in range(len(THETA_W)) if j != ORACLE}
    print("  ||f|| lower bounds for misspecified candidates:", {k: round(v, 1) for k, v in NLB.items()})
    t0 = time.time()
    gam = {j: greedy_gamma(j, N0 + T + 1) for j in range(len(THETA_W))}
    for j in gam:
        print(f"  gamma_ub ell_w={THETA_W[j]}: t=10 {gam[j][10]:.1f}  t={N0+T} {gam[j][N0+T]:.1f}"
              f"  -> beta_T = {B + math.sqrt(2*(gam[j][N0+T]+1+math.log(2/DELTA))):.2f}"
              f"   ({time.time()-t0:.1f}s)")

    runners = {"he": list(range(len(THETA_W))), "oracle": [ORACLE]}
    for j in range(len(THETA_W)):
        if j != ORACLE:
            runners[f"mis_{THETA_W[j]:g}"] = [j]

    res = {}
    for calib in ["theory", "beta3"]:
        for name, pool in runners.items():
            key = f"{calib}/{name}"
            res[key] = []
            for s in seeds:
                out = run(s, pool, T, calib, gam)
                res[key].append(out)
            ri = np.stack([o["r_inst"] for o in res[key]])
            rs = np.stack([o["r_simple"] for o in res[key]])
            nel = [len(o["elim"]) for o in res[key]]
            print(f"[{key:18s}] R_T/T={ri.mean(1).mean():.4f}  last-10 r_t={ri[:, -10:].mean():.4f}  "
                  f"simple_T={rs[:, -1].mean():.4f} ({100*rs[:, -1].mean()/CV_RANGE:.1f}% range)  "
                  f"elims/seed={np.mean(nel):.2f}  elim={[o['elim'] for o in res[key]][:3]}"
                  f"   ({time.time()-t0:.0f}s)", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    tag = "quick" if a.quick else f"s{len(seeds)}_T{T}"
    np.savez_compressed(
        OUT / f"rq1_rkhs_{tag}.npz",
        FTRUE=FTRUE, CV_TRUE=CV_TRUE, xg=xg, wg=wg, Z=Z_ANCH, a=A_ANCH,
        meta=json.dumps(dict(ELL_X=ELL_X, ELL_W_STAR=ELL_W_STAR, THETA_W=THETA_W, B=B, NORM=NORM,
                             SIGMA_EPS=SIGMA_EPS, DELTA=DELTA, ALPHA_TAIL=ALPHA_TAIL, NX=NX, NW=NW,
                             N0=N0, T=T, seeds=seeds, CV_OPT=CV_OPT, CV_RANGE=CV_RANGE,
                             NORM_LB={str(k): v for k, v in NLB.items()})),
        **{f"{k}/r_inst": np.stack([o["r_inst"] for o in v]) for k, v in res.items()},
        **{f"{k}/r_simple": np.stack([o["r_simple"] for o in v]) for k, v in res.items()},
        **{f"{k}/n_alive": np.array([[len(al) for al in o["alive"]] for o in v]) for k, v in res.items()},
        **{f"{k}/oracle_alive": np.array([[THETA_W[ORACLE] in al for al in o["alive"]] for o in v])
           for k, v in res.items()},
        **{f"{k}/alive_{w:g}": np.array([[w in al for al in o["alive"]] for o in v])
           for k, v in res.items() for w in THETA_W},
        **{f"{k}/beta_oracle": np.array([[b.get(THETA_W[ORACLE], np.nan) for b in o["beta"]] for o in v])
           for k, v in res.items()},
    )
    print("saved", OUT / f"rq1_rkhs_{tag}.npz")


if __name__ == "__main__":
    main()
