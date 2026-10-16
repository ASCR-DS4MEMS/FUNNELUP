# Demo

Applications of `funnelup` to the four forward models of the manuscript.
Each case folder holds the whole pipeline, one folder per step:

| Step | What it does |
|---|---|
| `1.gen_features` | full-model solves at draws of the uncertain input `xi`, and the local features `s` of each solve |
| `2.data_split` | the features of the first `N_feat` solves (training) and of the validation solves |
| `3.train` | the embedding `xi'' = g_dagger(g(xi))`, trained to minimize `E ||chi(s, xi) - chi(s, xi'')||^2` (optional hyperparameter search first) |
| `4.metrics` | `L` and `L_inf` on validation `xi` and validation features |
| `5.propagation` | the full and the embedded models on independent ensembles of `xi`, and the 1-Wasserstein distance between their QoI distributions |

| Case | Model | `chi` | `D -> d` | Time of `run_all.sh` (laptop) |
|---|---|---|---|---|
| `lorenz63_lin`, `lorenz63_nl` | Lorenz 63 with a closure term, t in [0, 15] | `(xi_1 + xi_2) y` or `xi_1 xi_2 y` | 2 -> 1 | a few minutes |
| `burgers_lin`, `burgers_nl` | steady viscous Burgers with a shock | Smagorinsky viscosity, `Cs = xi_1 + xi_2` or `xi_1 xi_2` | 2 -> 1 | a few minutes |
| `sa_channel` | 1D turbulent channel flow, Spalart-Allmaras (Re_tau = 5200) | right-hand side of the `nu_tilde` equation | 5 -> 1, 2, 3 | ~3 h serial, ~25 min with `N_WORKERS=8` |

## Running a case

    bash demo/<case>/run_all.sh                      # N_feat = 50, no search
    N_FEAT=1 bash demo/<case>/run_all.sh             # one full-model solve
    N_FEAT=5 N_TRIALS=20 bash demo/<case>/run_all.sh # 20-trial search

`N_FEAT` (default 50) is the number of full-model solves whose features
train the embedding; the test loss uses the same features and the
validation uses separate solves. `N_TRIALS` (default 0) is the number of
hyperparameter search trials: with 0, the embedding is trained with the
best hyperparameters found on HPC for the paper (`3.train/hpc_best_params`,
closest `N_feat`); with more, the search starts from them. The outputs go to
`demo/<case>/outputs/` (`OUT` to change it, `CLEAN=1` to replace it); the
run ends with a summary of `L`, `L_inf` and the W1 of each QoI. Each case
`README.md` lists the settings, the scripts of each step and what they
compute.

Install first, from the repository root: `pip install -e .` (the scripts
import `funnelup` and the shared code of `demo/common`).

## Regression test

`bash demo/run_reg.sh` (part of the CI, about 5 min on a laptop) runs every
case through every step with tiny settings: one full-model solve, a 2-trial
hyperparameter search starting from the HPC hyperparameters, 20 Adamax and
2 LBFGS steps, small validation and propagation ensembles. The SA solves
are cut to 2 short pseudo-time steps (`steps=2 dt=0.01`, unconverged, about
20 s each, 4 at a time). `demo/common/check_run.py` then checks the outputs
(files, HPO trials, finite `L`, `L_inf` and W1). It checks that the
machinery runs, not the accuracy of the results.

## Shared code

`demo/common/`: run arguments and data loading (`pipeline.py`), the
hyperparameter search space (`hpo.py`), loss normalization, QoIs
(`qoi.py`), propagation (`propagation.py`), the SA solver interface
(`sa_channel.py`), the recipes of a run (`run_recipes.py`), its summary
(`summarize_run.py`) and the checks of the regression test (`check_run.py`).

The paper runs (every setting of the manuscript, the stored results and the
scripts of the paper figures) are in `paper_cases/`.
