"""CLI entry point: ``python -m ccvar_bo.experiments.run --config <yaml>``.

Multi-problem paper-suite driver. Each problem can carry its own
``n_iterations`` budget; ``recipe_alpha`` from the config is converted to
botorch's ``bot_alpha`` once and reused.

YAML schema:

    seeds: [0, 1, 2]
    recipe_alpha: 0.1
    beta: 2.0                     # unused here; methods read their own
    n_initial: 5
    problems:
      branin:      {n_iterations: 5}
      hartmann_m5: {n_iterations: 5}
    methods: [random_search, vanilla_ei, rho_ucb, credal_rho_ucb]
    results_dir: results/paper_suite_smoke
    parallelism:
      n_procs: 1                  # 1 or "auto"; only n_procs=1 is wired today

Backward compat: the legacy single-problem ``problem``/``alpha``/``n_iters``
schema is still accepted.
"""
from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import os
import pickle
from pathlib import Path
from typing import Any

import yaml

from ccvar_bo.core.alpha import recipe_to_bot
from ccvar_bo.core.cvar import (
    calibrate_entropic_theta,
    get_entropic_theta,
    set_entropic_theta,
    set_risk,
)
from ccvar_bo.core.loop import compute_oracle, run_bo
from ccvar_bo.problems import get_problem


def _oracle_cache_dir() -> Path:
    return Path(os.environ.get(
        "CCVAR_ORACLE_CACHE_DIR",
        Path(__file__).resolve().parents[1] / "data" / "oracle_cache"))


def _estimate_loss_std(problem, n_x: int = 12, seed: int = 12345) -> float:
    """Typical spread of the loss over W at a fixed design (mean over a seeded
    Sobol design sample of the per-x std over the atom set). This is the scale the
    risk measure aggregates, used to calibrate the entropic theta to CVaR."""
    import torch
    from torch.quasirandom import SobolEngine
    eng = SobolEngine(dimension=problem.d_x, scramble=True, seed=seed)
    u = eng.draw(n_x, dtype=problem.dtype).to(problem.device)
    lo, hi = problem.bounds_design[0], problem.bounds_design[1]
    X = lo + u * (hi - lo)
    with torch.no_grad():
        Y = problem.evaluate_on_atoms(X)                 # (n_x, M)
    return float(Y.std(dim=1).mean().item())


def _entropic_theta_for(problem, alpha: float) -> float:
    """Calibrated entropic theta for this (problem, alpha), disk-cached in a small
    sidecar so every array task / seed reuses ONE value (deterministic anyway, but
    this also avoids re-running the loss-scale sample on expensive problems)."""
    key = getattr(problem, "oracle_cache_key", problem.name)
    path = _oracle_cache_dir() / f"{key}_entropic_theta_alpha{alpha:g}.pkl"
    if path.exists():
        try:
            with open(path, "rb") as f:
                return float(pickle.load(f)["theta"])
        except Exception:  # noqa: BLE001 -- corrupt sidecar -> recompute
            pass
    sigma = _estimate_loss_std(problem)
    theta = calibrate_entropic_theta(sigma, alpha)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"theta": theta, "sigma": sigma}, f)
    os.replace(tmp, path)
    print(f"[risk] entropic theta={theta:.4g} (loss-std~{sigma:.4g}) for {problem.name}", flush=True)
    return theta


def _configure_risk(problem, risk: str, alpha: float) -> float | None:
    """Activate ``risk`` process-wide; for entropic also set the calibrated theta.
    Returns the theta (None unless entropic) so workers can be given it directly."""
    set_risk(risk)
    if risk == "entropic":
        theta = _entropic_theta_for(problem, alpha)
        set_entropic_theta(theta)
        return theta
    return None


def _load_or_compute_oracle(problem, alpha, risk: str = "cvar"):
    """Disk-cached dense-MC CVaR oracle for problems that OPT IN via
    ``problem.cache_oracle = True`` (default off -> unchanged behaviour, e.g.
    microgrid recomputes as before). Keyed by ``problem.oracle_cache_key``
    (defaults to ``problem.name``) + alpha, and validated by a hash of
    ``W_atoms`` so a changed objective auto-invalidates. Atomic write
    (tmp+os.replace) makes it safe under concurrent array tasks: they may race
    to compute, but readers only ever see a complete file, and later
    tasks/reruns skip the ~minutes-long recompute."""
    if not getattr(problem, "cache_oracle", False):
        return compute_oracle(problem, alpha)
    key = getattr(problem, "oracle_cache_key", problem.name)
    cache_dir = _oracle_cache_dir()
    atoms_hash = hashlib.md5(
        problem.W_atoms.detach().cpu().numpy().tobytes()).hexdigest()[:16]
    # CVaR keeps the historic filename (byte-for-byte cache reuse); other measures
    # get a risk-tagged file so their distinct oracles never collide with it.
    risk_tag = "" if risk == "cvar" else f"_{risk}"
    path = cache_dir / f"{key}{risk_tag}_alpha{alpha:g}.pkl"
    if path.exists():
        try:
            with open(path, "rb") as f:
                cached = pickle.load(f)
            if cached.get("_atoms_hash") == atoms_hash:
                print(f"[oracle] {problem.name}: loaded cache {path.name}", flush=True)
                return {k: v for k, v in cached.items() if k != "_atoms_hash"}
        except Exception:  # noqa: BLE001 -- corrupt/partial cache -> recompute
            pass
    print(f"[oracle] {problem.name}: computing dense-MC CVaR oracle ...", flush=True)
    oracle = compute_oracle(problem, alpha)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump({**oracle, "_atoms_hash": atoms_hash}, f)
    os.replace(tmp, path)   # atomic
    return oracle


def _worker_run_one(args: dict[str, Any]) -> dict[str, Any]:
    """Single (method, seed) job run inside a multiprocessing pool worker.

    Each worker rebuilds the problem from its registered name (cheap thanks
    to the on-disk truth cache) and pins torch to a single thread to avoid
    thread oversubscription when the pool fans out across cores.
    """
    import torch
    torch.set_num_threads(1)

    # Re-activate the risk measure in this worker process (robust to spawn as well
    # as fork); theta is passed in so no per-worker loss-scale recompute happens.
    set_risk(args.get("risk", "cvar"))
    if args.get("entropic_theta") is not None:
        set_entropic_theta(args["entropic_theta"])

    method     = args["method"]
    seed       = args["seed"]
    problem    = get_problem(args["problem_name"])
    out_dir    = Path(args["out_dir"])
    n_init     = args["n_init"]
    n_iters    = args["n_iterations"]
    bot_alpha  = args["bot_alpha"]
    oracle     = args["oracle"]
    res = run_bo(
        problem=problem,
        method=method,
        seed=seed,
        alpha=bot_alpha,
        n_init=n_init,
        n_iters=n_iters,
        oracle_cache=oracle,
        verbose=False,
        acqf_options=args.get("acqf_options"),
    )
    path = out_dir / f"{method}_seed{seed}.pkl"
    with open(path, "wb") as f:
        pickle.dump(res, f)
    final_cvar = float(res.incumbent_true_cvar[-1].item())
    regret = final_cvar - oracle["true_cvar_oracle"]
    return {
        "method": method,
        "seed": seed,
        "final_cvar": final_cvar,
        "regret": regret,
        "path": str(path),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run a CVaR-BO benchmark sweep.")
    p.add_argument("--config", required=True, type=str, help="Path to YAML config.")
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip (method, seed) jobs whose output pkl already exists. Useful for resuming an interrupted sweep.",
    )
    p.add_argument(
        "--only-problem",
        type=str,
        default=None,
        help="Run only this problem from the config (must be one of the configured problems).",
    )
    p.add_argument(
        "--only-method",
        type=str,
        default=None,
        help="Run only this method (must be in the config's methods list).",
    )
    p.add_argument(
        "--only-seed",
        type=int,
        default=None,
        help="Run only this seed (must be in the config's seeds list).",
    )
    p.add_argument(
        "--risk",
        type=str,
        default=None,
        choices=["cvar", "var", "entropic"],
        help="Risk measure to optimize/evaluate (default: config 'risk' or 'cvar'). "
             "All are monotone + cash-invariant; VaR reuses alpha, entropic calibrates "
             "theta to CVaR at the problem's loss scale.",
    )
    return p.parse_args()


def _is_paper_schema(cfg: dict[str, Any]) -> bool:
    return "problems" in cfg and isinstance(cfg["problems"], dict)


def _run_one_problem(
    problem_name: str,
    n_iterations: int,
    methods: list[str],
    seeds: list[int],
    bot_alpha: float,
    n_init: int,
    out_root: Path,
    n_procs: int = 1,
    skip_existing: bool = False,
    acqf_options: dict[str, Any] | None = None,
    risk: str = "cvar",
) -> None:
    problem = get_problem(problem_name)
    # Non-CVaR measures write to a risk-tagged sibling dir so they never overwrite
    # the CVaR results (and the plotters can read whichever measure they want).
    subdir = problem.name if risk == "cvar" else f"{problem.name}_{risk}"
    out_dir = out_root / subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Activate the risk measure BEFORE the oracle (which uses true_cvar) and share
    # the calibrated entropic theta with every worker job.
    entropic_theta = _configure_risk(problem, risk, bot_alpha)

    jobs = [
        {
            "method": method,
            "seed": seed,
            "problem_name": problem_name,
            "n_init": n_init,
            "n_iterations": n_iterations,
            "bot_alpha": bot_alpha,
            "out_dir": str(out_dir),
            "acqf_options": acqf_options,
            "risk": risk,
            "entropic_theta": entropic_theta,
        }
        for method in methods
        for seed in seeds
    ]
    if skip_existing:
        before = len(jobs)
        jobs = [j for j in jobs if not (out_dir / f"{j['method']}_seed{j['seed']}.pkl").exists()]
        print(f"[run] {problem.name}: skip_existing=True -> {before - len(jobs)} of {before} pkls already present, {len(jobs)} remaining", flush=True)
        if not jobs:
            return

    oracle = _load_or_compute_oracle(problem, bot_alpha, risk=risk)
    print(f"[oracle] {problem.name} ({risk}): true_cvar_oracle = {oracle['true_cvar_oracle']:.6f}")
    for j in jobs:
        j["oracle"] = oracle

    total = len(jobs)
    print(f"[run] {problem.name}: dispatching {total} (method, seed) jobs across {n_procs} worker(s)", flush=True)

    if n_procs <= 1:
        for i, job in enumerate(jobs, 1):
            print(f"[run] [{i}/{total}] {problem.name} method={job['method']} seed={job['seed']} n_iters={n_iterations}", flush=True)
            result = _worker_run_one(job)
            print(
                f"[run] [{i}/{total}] done method={result['method']} seed={result['seed']}  "
                f"final_cvar={result['final_cvar']:.4f} regret={result['regret']:+.4f}",
                flush=True,
            )
    else:
        # Use a fresh Pool so torch.set_num_threads(1) in the worker takes
        # effect per process. imap_unordered streams results as they finish.
        ctx = mp.get_context("fork")  # cheap copy-on-write; oracle stays shared
        with ctx.Pool(processes=n_procs) as pool:
            for i, result in enumerate(pool.imap_unordered(_worker_run_one, jobs), 1):
                print(
                    f"[run] [{i}/{total}] done method={result['method']} seed={result['seed']}  "
                    f"final_cvar={result['final_cvar']:.4f} regret={result['regret']:+.4f}",
                    flush=True,
                )


def _main_paper(
    cfg: dict[str, Any],
    skip_existing: bool = False,
    only_problem: str | None = None,
    only_method: str | None = None,
    only_seed: int | None = None,
    risk: str = "cvar",
) -> None:
    seeds: list[int] = [int(s) for s in cfg["seeds"]]
    recipe_alpha = float(cfg["recipe_alpha"])
    bot_alpha = recipe_to_bot(recipe_alpha)
    n_init = int(cfg["n_initial"])
    methods: list[str] = list(cfg["methods"])
    acqf_options = cfg.get("acqf_options")
    out_root = Path(cfg.get("results_dir", "results"))
    raw_n_procs = cfg.get("parallelism", {}).get("n_procs", 1)
    if raw_n_procs == "auto" or raw_n_procs is None:
        n_procs = max(1, (os.cpu_count() or 1) // 2)
    else:
        n_procs = max(1, int(raw_n_procs))
    if only_problem is not None and only_problem not in cfg["problems"]:
        raise SystemExit(
            f"--only-problem {only_problem!r} not in config problems: {list(cfg['problems'])}"
        )
    if only_method is not None:
        if only_method not in methods:
            raise SystemExit(f"--only-method {only_method!r} not in config methods: {methods}")
        methods = [only_method]
    if only_seed is not None:
        if only_seed not in seeds:
            raise SystemExit(f"--only-seed {only_seed!r} not in config seeds: {seeds}")
        seeds = [only_seed]
    print(f"[run] parallelism: n_procs={n_procs}")
    for problem_name, problem_cfg in cfg["problems"].items():
        if only_problem is not None and problem_name != only_problem:
            continue
        n_iterations = int(problem_cfg["n_iterations"])
        _run_one_problem(
            problem_name=problem_name,
            n_iterations=n_iterations,
            methods=methods,
            seeds=seeds,
            bot_alpha=bot_alpha,
            n_init=n_init,
            out_root=out_root,
            n_procs=n_procs,
            skip_existing=skip_existing,
            acqf_options=acqf_options,
            risk=risk,
        )


def _main_legacy(cfg: dict[str, Any], skip_existing: bool = False, risk: str = "cvar") -> None:
    """Legacy single-problem schema for the phase-1 smoke configs."""
    problem_name: str = cfg["problem"]
    alpha: float = float(cfg["alpha"])
    methods: list[str] = list(cfg["methods"])
    n_init: int = int(cfg["n_init"])
    n_iters: int = int(cfg["n_iters"])
    seeds: list[int] = [int(s) for s in cfg["seeds"]]
    output_dir = Path(cfg.get("output_dir", "results"))
    _run_one_problem(
        problem_name=problem_name,
        n_iterations=n_iters,
        methods=methods,
        seeds=seeds,
        bot_alpha=alpha,
        n_init=n_init,
        out_root=output_dir,
        skip_existing=skip_existing,
        risk=risk,
    )


def main() -> None:
    args = _parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    risk = args.risk or cfg.get("risk", "cvar")
    if _is_paper_schema(cfg):
        _main_paper(
            cfg,
            skip_existing=args.skip_existing,
            only_problem=args.only_problem,
            only_method=args.only_method,
            only_seed=args.only_seed,
            risk=risk,
        )
    else:
        if any(v is not None for v in (args.only_problem, args.only_method, args.only_seed)):
            raise SystemExit("--only-problem / --only-method / --only-seed require paper-schema configs.")
        _main_legacy(cfg, skip_existing=args.skip_existing, risk=risk)


if __name__ == "__main__":
    main()
