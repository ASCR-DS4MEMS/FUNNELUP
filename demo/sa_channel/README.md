# SA channel case

Steady 1D turbulent channel flow at `Re_tau = 5200` with the Spalart-Allmaras
model (ChannelRANS1D, `RANSSolver(...).run_simulation(steps=20, dt=10)`, a
pseudo-time march to steady state). The uncertain inputs are the SA
coefficients `xi = (sigmav, cb1, cb2, cw2, cw3)` (D = 5), distributed
according to the posterior of a Bayesian calibration against DNS, known only
through 40000 MCMC samples (`demo/sa_mse/model_mcmc9/samples.npz`, first 5
columns; every draw of `xi` is a row drawn with replacement). The intermediate
quantity `chi` is the right-hand side `P - D + T` of the `nu_tilde*` equation,
without the momentum equation (`SpalartAllmaras_RHS` in
`funnelup/functions/sa.py`, consistent with `issueSA.tex`). The features are
`[dyU+, nu_tilde*, y*, dynu*, dyynu*]` (`y* = y / delta`) on 100 log-spaced
`y+` points of each solve (`sa_features` in `demo/common/sa_channel.py`,
interpolation as in `demo/sa_mse/data_utils.py`). The embedding compresses
`xi` to d = 1, 2 or 3.

QoIs (`qoi_sa` in `demo/common/qoi.py`): `U+` and `nu_t*` at `y+ = 100` and
`1000`, interpolated in `log y+` on the solver grid of the converged state.

A solve fails, and is recorded (never retried), if a state is not finite or
the residual norm of the final state exceeds `residual_tolerance` (1e-4;
converged solves reach about 1e-5 or less). A solve takes about 45 s.

## Runs

A training run is identified by four command-line arguments:

- `--n_feat <n>`: number of train full-model solves (and of test solves),
  one of `n_feat_list` of `2.data_split` (`[1, 5, 10, 50]`);
- `--test_solves true|false`: test features from `n_feat` separate test
  solves (embedding cost `2 * n_feat` solves), or test features = train
  features (cost `n_feat` solves);
- `--aug none|transient`: `transient` appends the features of the
  intermediate pseudo-time states 1 to 19 of each train solve (no extra
  solve). There is no noise augmentation: noisy points leave the physical
  range (`y*` or `nu_tilde* <= 0`, `chi` up to 1e4 times its recorded values)
  and the float32 gradient of `chi` overflows there;
- `--latent_dim <d>`: dimension of the embedded space.

Its outputs are named `N_feat_<n>_test_solves_<bool>_aug_<mode>_d_<d>`.

The runs come in two stages:

1. **sweep:** d = 1, 2, 3 at `n_feat = 50`, test solves, no augmentation;
2. **variations:** every `n_feat` (1, 5, 10, 50), test_solves of
   `variations_test_solves` (`[false]`: test loss on the recorded train
   features) and aug mode (`none`: final states;
   `transient`: intermediate and final states) is trained at every d of
   `latent_dim_variations` (`[1, 2, 3]`) in `3.train/recipes/recipe.yml`,
   except the sweep runs: 24 runs, each with its own HPO
   (`hpo_from_sweep: false`), then metrics and propagation;
   `bash run.sh variations <d>` runs one d only. Steps 4 and 5 write one
   table per d and aug mode (rows: n_feat).

## Steps

Each step folder holds its scripts, `recipes/recipe.yml` and `run.sh`. Paths
in a recipe are relative to its step folder. Run every command from its
step folder; `<run>` stands for `--n_feat <n> --test_solves <bool> --aug
<mode> --latent_dim <d>`.

| Step | Commands | Output |
|---|---|---|
| 1. Full-model solves | `python gen_features.py recipes/recipe.yml`, `python plot_solutions.py recipes/recipe.yml` | `data_features/features.npz` (200 train, 200 test, 200 val successful solves, in this order: `xi`, `U+`, `nu_t*`, residual, features of the final state and of the intermediate states; failed `xi` recorded), `data_features/solutions.png` |
| 2. Data split | `python data_split.py recipes/recipe.yml` | `data_splits/N_feat_<n>/{train,test,val}.npz` |
| 3. HPO and training | `python hpo.py recipes/recipe.yml <run>` then `python train.py recipes/recipe.yml <run>` | `hpo/<name>/` (sqlite study, `best_params.json`), `models/<name>/` (`model_best.pt`, `test_loss.csv` with `L` and `L_inf`, `run.json`) |
| 4. Validation metrics | `python metrics.py recipes/recipe.yml <run>` and `python fig_test_loss.py recipes/recipe.yml <run>`, then `python tab_val_loss.py recipes/recipe.yml` | `metrics/<name>.json`, `metrics/val_loss_vs_d.{csv,tex}` (sweep), `metrics/val_loss_d_<d>_test_solves_<bool>_aug_<mode>.{csv,tex}` (per d and aug mode), `figures/test_loss_<name>.{pdf,png}` |
| 5. Propagation | `python propagate_reference.py recipes/recipe.yml` (once), then `python propagate_embedded.py recipes/recipe.yml <run>`, `python metrics_propagation.py recipes/recipe.yml <run>`, `python fig_pdfs.py recipes/recipe.yml <run>` and `python fig_corner.py recipes/recipe.yml <run>`, then `python tab_propagation.py recipes/recipe.yml` | `propagation/{full_A,full_B,collapsed,embedded_<name>}.npz`, `propagation_metrics/<name>.json`, `propagation_metrics/propagation_vs_d.{csv,tex}` (sweep), `propagation_metrics/propagation_d_<d>_test_solves_<bool>_aug_<mode>.{csv,tex}` (per d and aug mode), `propagation_metrics/propagation_vs_Nfeat{,_transient}.{csv,tex}` (paper: the per-d table at `paper_latent_dim` = 3, no test solves, aug none / transient), `propagation_metrics/propagation_vs_d_paper.{csv,tex}` (paper Table 2: one row per d at N_feat = `paper_n_feat` (1), no test solves, aug none, the runs of `pdfs_vs_d_paper`; W1 fraction per QoI and best HPO test loss), `figures/pdfs_<name>.{pdf,png}` (QoI PDFs: full and embedded models on A), `figures/pdfs_vs_d_paper` and `figures/pdfs_vs_Nfeat_paper` (paper, `python fig_pdfs_paper.py recipes/recipe.yml`: full model and embedded models at d = 1, 2, 3 for N_feat = `paper_n_feat` (1), and at N_feat = `paper_pdf_n_feat_list` (1, 5, 10, 50) for d = `paper_latent_dim` (3); no test solves, aug none; N_feat 1, 5, 10, 50 in blue, green, cyan, red, d = 1, 2, 3 in blue, grey, red, solid), `figures/corner_<name>.{pdf,png}` (corner plots of `xi` and `xi''`) |

Everything in sequence: `bash run_all.sh sweep`, then
`bash run_all.sh variations` (each `run.sh`
takes the same `sweep` or `variations` argument, except those of steps 1 and
2).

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
  calibration (`demo/sa_mse`), `[0.6, 0.125, -1, 0.001, 1.75]` to
  `[1, 0.14, 1, 0.4, 2.5]`, widened by 10% of its range on each side.
- Normalization: the chi term of the training loss is divided by
  `E_s[Var_xi(chi)]` (variance of `chi` over the fixed LBFGS `xi`, averaged
  over the recorded training features; in `run.json`), so a loss of 1 is about
  that of an embedding that ignores `xi`; the recipe weight is 1. The encoder
  standardizes `xi` with the mean and standard deviation of `p_xi` (an
  unbounded decoder destandardizes its output); these moments are buffers of
  the model, saved in its checkpoints.
- HPO (`n_trials` = 50 trials, resumable, no pruning): first hidden-layer
  width and number of hidden layers, batch sizes of the features and of
  `xi`, learning rate.
- Validation (step 4): `L` and `L_inf` on 1000 new `xi` x the features of the
  200 val solves.
- Propagation (step 5): two independent ensembles of 200 `xi`, A and B. All
  errors (W1 and moment errors per QoI) are against the full model on B: the
  full model on A gives the MC noise floor, the collapsed input (one solve at
  the mean `xi`) the maximal error, and the embedded model runs on
  `xi'' = g_dagger(g(xi_A))`. The tables report, per QoI, W1 and the fraction
  (in percent) that places it between the floor (0) and the collapsed input
  (100). Also in the per-run JSON: moment errors, coverage of the visited
  features (per feature) against the recorded and augmented training
  features, failed solves.

## HPC notes

- Step 1 is about 7.5 h serial (600 solves); `propagate_reference.py` about
  5 h (401 solves) and each `propagate_embedded.py` about 2.5 h (200 solves).
- `gen_features.py`, `propagate_reference.py` and `propagate_embedded.py`
  run their solves in parallel, one process per task of the Slurm job
  (`SLURM_NPROCS`), each with one thread of every math library
  (`demo/common/solve_launcher.sh`); the results are the same as in serial.
  Outside Slurm they are serial, unless `N_WORKERS=<n>` (n solves at a time). The HPO of a run is split over
  `n_hpo_workers` (10) processes sharing its Optuna study, each pinned to its
  own cores (`demo/common/hpo_parallel.sh`).
  Reruns on a Slurm system: `paper_cases/hpc/README.md`.
- Steps 3, 4 and 5 (`propagate_embedded.py` onward) are independent across
  runs: submit them as separate jobs.
- `train.py` stops if `models/<name>` exists; remove or rename old runs first.
- Training is on the CPU by default (`enable_mps`, `enable_cuda` in the
  training recipe) for reproducible runs.
