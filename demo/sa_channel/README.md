# SA channel case

Steady 1D turbulent channel flow at `Re_tau = 5200` with the Spalart-Allmaras
model (ChannelRANS1D, `RANSSolver(...).run_simulation(steps=20, dt=10)`, a
pseudo-time march to steady state). The uncertain inputs are the SA
coefficients `xi = (sigmav, cb1, cb2, cw2, cw3)` (D = 5), distributed
according to the posterior of a Bayesian calibration against DNS, known only
through 40000 MCMC samples (`1.gen_features/data/posterior_samples.npz`,
first 5 columns; every draw of `xi` is a row drawn with replacement). The intermediate
quantity `chi` is the right-hand side `P - D + T` of the `nu_tilde*` equation,
without the momentum equation (`SpalartAllmaras_RHS` in
`funnelup/functions/sa.py`). The features are
`[dyU+, nu_tilde*, y*, dynu*, dyynu*]` (`y* = y / delta`) on 100 log-spaced
`y+` points of each solve, wall excluded (`sa_features` in
`demo/common/sa_channel.py`). The embedding compresses
`xi` to d = 1, 2 or 3.

QoIs (`qoi_sa` in `demo/common/qoi.py`): `U+` and `nu_t*` at `y+ = 100` and
`1000`, interpolated in `log y+` on the solver grid of the converged state.

A solve fails, and is recorded (never retried), if a state is not finite or
the residual norm of the final state exceeds `residual_tolerance` (1e-4;
converged solves reach about 1e-5 or less). A solve takes about 45 s.

## Running the demo

From anywhere:

    bash demo/sa_channel/run_all.sh

| Setting (environment variable) | Default | Meaning |
|---|---|---|
| `N_FEAT` | 50 | full-model solves whose local features train the embedding; the test loss uses the same features (no test solves), the validation uses separate solves |
| `N_TRIALS` | 0 | hyperparameter search trials; 0: train with the best hyperparameters found on HPC (`3.train/hpc_best_params`, closest N_feat); >= 1: a search whose first trial uses them |
| `D` | 3 | dimension of the embedding (d = 1, 2, 3 have stored hyperparameters) |
| `N_WORKERS` | 1 | full-model solves at a time |
| `OUT` | `outputs` | output folder (in `demo/sa_channel/`); an existing one is refused unless `CLEAN=1` |
| `SET` | | more recipe values, e.g. `SET="num_steps_adam=500 n_propagation_samples=100"` |

Run time: dominated by the full-model solves, about 45 s each: N_FEAT + 50 validation solves in step 1, 2 x 50 + 1 reference and 50 embedded solves in step 5, i.e. about 3 h serial at N_FEAT = 50, or about 25 min with N_WORKERS=8. The run is named `N_feat_<n>_test_solves_false_aug_none_d_<d>`; at the end, `run_all.sh`
prints the validation `L` and `L_inf` and, per QoI, the W1 of the embedded
model next to the noise floor and the collapsed input
(`demo/common/summarize_run.py`).

The recipes of the steps (`<step>/recipes/recipe.yml`) hold the demo
defaults; `run_all.sh` copies them to `<OUT>/<step>/recipes/recipe.yml` with
the settings above (`demo/common/run_recipes.py`), and every step writes to
`<OUT>/<step>/`. The recipes of the paper runs, with every setting of the
manuscript, are in `paper_cases/sa_channel/`.

## Steps

Run from the step folder, with the recipe of the run (`<OUT>/<step>/recipes/recipe.yml`);
`<run>` stands for `--n_feat <n> --test_solves false --aug none --latent_dim <d>`.

| Step | Commands | Outputs (in `<OUT>/<step>/`) |
|---|---|---|
| 1. Full-model solves | `python gen_features.py <recipe>`, `python plot_solutions.py <recipe>` | `data_features/features.npz` (train then validation solves, their local features; failed `xi` recorded), `data_features/solutions.png` |
| 2. Split | `python data_split.py <recipe>` | `data_splits/N_feat_<n>/{train,test,val}.npz` |
| 3. Embedding | `python hpo.py <recipe> <run>` (if `N_TRIALS` >= 1), `python train.py <recipe> <run>` | `hpo/<run>/` (`best_params.json`, Optuna study), `models/<run>/` (`model_best.pt`, `test_loss.csv` with `L` and `L_inf`, `run.json`) |
| 4. Validation | `python metrics.py <recipe> <run>`, `python fig_test_loss.py <recipe> <run>` | `metrics/<run>.json` (`L`, `L_inf` on validation `xi` x validation features), `figures/test_loss_<run>.{pdf,png}` |
| 5. Propagation | `python propagate_reference.py <recipe>`, then `python propagate_embedded.py <recipe> <run>`, `python metrics_propagation.py <recipe> <run>`, `python fig_pdfs.py <recipe> <run>`, `python fig_corner.py <recipe> <run>` | `propagation/{full_A,full_B,collapsed,embedded_<run>}.npz`, `propagation_metrics/<run>.json` (W1 and moment errors per QoI), `figures/pdfs_<run>`, `figures/corner_<run>` |

## What is computed

- Training: `num_steps_adam` Adamax steps over the training features,
  whatever their number (new `xi` drawn from the posterior samples at every
  step), then `num_steps_lbfgs` LBFGS steps on a fixed pool of `n_xi_lbfgs`
  (1024) `xi` and at most `lbfgs_num_data` (10000) training features. The
  test loss uses a separate fixed pool of `n_xi_test` (1024) `xi`, all of them
  for every test batch; the model with the lowest test loss is
  `model_best.pt` and the HPO minimizes it. `test_loss.csv` records `L`
  (`unweighted_mse_out`) and `L_inf` (`unweighted_linf_out`) after every
  epoch and LBFGS step. The decoder output range is the prior box of the
  calibration, `[0.6, 0.125, -1, 0.001, 1.75]` to `[1, 0.14, 1, 0.4, 2.5]`,
  widened by 10% of its range on each side, except at the limits of the
  model: `cb2 >= -1` and `cw2 >= 0`.
- Normalization: the chi term of the training loss is divided by
  `E_s[Var_xi(chi)]` (variance of `chi` over the fixed LBFGS `xi`, averaged
  over the recorded training features; in `run.json`), so a loss of 1 is about
  that of an embedding that ignores `xi`; the recipe weight is 1. The encoder
  standardizes `xi` with the mean and standard deviation of `p_xi` (an
  unbounded decoder destandardizes its output); these moments are buffers of
  the model, saved in its checkpoints.
- HPO (`N_TRIALS` trials, none by default; resumable, no pruning; the first
  trial uses the best hyperparameters found on HPC): first hidden-layer
  width and number of hidden layers, batch sizes of the features and of
  `xi`, learning rate.
- Validation (step 4): `L` and `L_inf` on 1000 new `xi` x the features of the
  validation solves (`n_val_solves`).
- Propagation (step 5): two independent ensembles of `n_propagation_samples` `xi`, A and B. All
  errors (W1 and moment errors per QoI) are against the full model on B: the
  full model on A gives the MC noise floor, the collapsed input (one solve at
  the mean `xi`) the maximal error, and the embedded model runs on
  `xi'' = g_dagger(g(xi_A))`. The per-run JSON reports, per QoI, W1 and the
  fraction that places it between the floor (0) and the collapsed input (1),
  and also moment errors, coverage of the visited
  features (per feature) against the recorded and augmented training
  features, failed solves.

## Notes

- `train.py` stops if `models/<run>` exists: use a new `OUT` or `CLEAN=1`.
- Training is on the CPU by default (`enable_mps`, `enable_cuda` in the
  training recipe).
- On macOS, `import funnelup` sets `KMP_DUPLICATE_LIB_OK=TRUE` (torch and the
  CVODE solver each ship an OpenMP runtime).
- To redo the paper runs, see `paper_cases/README.md`.
