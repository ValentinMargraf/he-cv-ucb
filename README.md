# HE-CV-UCB: CVaR Bayesian Optimization with Unknown GP Hyperparameters

Code for the AAAI-27 paper. HE-CV-UCB keeps a finite set of candidate GP surrogates,
eliminates candidates that are inconsistent with the observations, queries where the
surviving candidates disagree, and recommends a design that is robust across them.

## Install

```bash
pip install -e .          # Python >= 3.13; torch 2.6, gpytorch 1.15.2, botorch 0.17.2, Box2D 2.3.10
```

## Layout

| path | content |
|---|---|
| `ccvar_bo/methods/_pool.py` | Algorithm 1 (elimination, doubly-optimistic acquisition, lacing, recommendation) |
| `ccvar_bo/methods/transfer_ucb.py` | HE-CV-UCB over a transferred candidate pool |
| `ccvar_bo/methods/transfer_baselines.py` | baselines on the same pool: select-{UCB,TS,KG}, BMA-UCB |
| `ccvar_bo/baselines/` | CV-UCB, CV-TS (Nguyen et al. 2021), rho-KG^apx (Cakmak et al. 2020), random search |
| `ccvar_bo/problems/` | spike, robot pushing, reactor, SPEAR benchmarks |
| `ccvar_bo/experiments/run.py` + `configs/` | experiment runner and the paper's configs |
| `notebooks/` | one notebook per paper figure |

## Reproducing the paper

Run experiments with `python -m ccvar_bo.experiments.run --config <config>`; results are
written to `results/`. Then run the figure notebooks.

| paper | run | plot |
|---|---|---|
| Fig. 1 (spike objective) | — | `notebooks/fig1_spike_testbed.ipynb` |
| Fig. 2, RQ1 (certified-RKHS toy) | `python notebooks/rq1_rkhs/rq1_rkhs_run.py --seeds 10 --T 150` | `python notebooks/rq1_rkhs/rq1_rkhs_plot_paper.py notebooks/rq1_rkhs/results/rq1_rkhs_s10_T150.npz --calib beta3 --panels 2` (appendix: `--calib theory`) |
| Fig. 3, RQ2 (spike) | `python experiments/spike_escape_gate.py --K 8 --seeds 20 --out results/spike_escape` | `notebooks/fig_synthetic_spike.ipynb` |
| Fig. 4, RQ3 (real-world) | configs `exp_pushing_lv_tr_bo.yaml`, `exp_reactor_bo_fair.yaml`, `exp_spear_cluster_bo.yaml`, `exp_spear_cluster_uniform.yaml` | `notebooks/fig_realworld_and_recommender_grid.ipynb` |
| Fig. 5, RQ4 (vs. from-scratch MLE) | same configs | `notebooks/fig_mle_comparison.ipynb` |
| App.: VaR, budgets | `exp_reactor_bo_fair.yaml` with `--risk var` | `notebooks/fig_appendix_var_and_budgets.ipynb` |
| App.: elimination ablation | above + `python experiments/spike_elim_run.py` | `notebooks/fig_ablation.ipynb` |
| App.: recommender rules | logged in every HE-CV-UCB run | `notebooks/fig_realworld_and_recommender_grid.ipynb` |
| App.: beta / pool-size study | `exp_reactor_beta_sweep_b{1,3,9}.yaml`, `exp_reactor_k_sweep.yaml`, `exp_reactor_kb_k{3,9,18}_b{1,9}.yaml` | `python _plot_sensitivity_beta.py`, `python _plot_sensitivity_k.py` |
| App.: Wilcoxon tests | — | `python _sig_win_tie_loss.py` |

The transferred candidate pools are shipped pre-built (`_spear_cluster_*.json`,
`ccvar_bo/problems/pushing_lv_bo_experts/`, `data/reactor_bo_experts/`); the scripts in
`ccvar_bo/experiments/build_*_experts.py` rebuild them. True-CVaR oracles are cached in
`ccvar_bo/data/oracle_cache/`.

Licensed under the MIT License (see `LICENSE`).

SPEAR runtimes come from AClib (`_aclib_spear.npz`); the pushing simulator in
`ccvar_bo/problems/_vendor/push/` is adapted from the robot-pushing benchmark of Wang et al.
