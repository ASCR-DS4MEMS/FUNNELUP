# Burgers case, nonlinear closure

Steady viscous Burgers equation with a shock and a Smagorinsky turbulent
viscosity `nu_t = (Cs dx)^2 |du/dx|` (the intermediate quantity `chi`), with
`Cs = w1 * w2` and `xi = (w1, w2) ~ U(0, 4)^2`. The embedding compresses `xi`
(D = 2) to d = 1. The features are the face values of `du/dx`
(`NonLinear_Burgers_Simulator.compute_feature_parameters` in
`funnelup/simulators/burgers.py`); the QoIs are computed by `qoi_burgers` in
`demo/common/qoi.py`.

QoIs: the maximum slope `max |du/dx|` and the shock width (distance between
the points where `u = 0.5` and `u = -0.5`). The shock location and `u(0.25)`
are not used: with the symmetric boundary conditions they are the same for
every `xi`.

## Running the demo

From anywhere:

    bash demo/burgers_nl/run_all.sh

| Setting (environment variable) | Default | Meaning |
|---|---|---|
| `N_FEAT` | 50 | full-model solves whose local features train the embedding; the test loss uses the same features (no test solves), the validation uses separate solves |
| `N_TRIALS` | 0 | hyperparameter search trials; 0: train with the best hyperparameters found on HPC (`3.train/hpc_best_params`, closest N_feat); >= 1: a search whose first trial uses them |
| `OUT` | `outputs` | output folder (in `demo/burgers_nl/`); an existing one is refused unless `CLEAN=1` |
| `SET` | | more recipe values, e.g. `SET="num_steps_adam=500 n_propagation_samples=100"` |

Run time: about 2 min at N_FEAT = 1 and 3-4 min at 50 on a laptop (training dominates). The run is named `N_feat_<n>_test_solves_false_aug_false`; at the end, `run_all.sh`
prints the validation `L` and `L_inf` and, per QoI, the W1 of the embedded
model next to the noise floor and the collapsed input
(`demo/common/summarize_run.py`).

The recipes of the steps (`<step>/recipes/recipe.yml`) hold the demo
defaults; `run_all.sh` copies them to `<OUT>/<step>/recipes/recipe.yml` with
the settings above (`demo/common/run_recipes.py`), and every step writes to
`<OUT>/<step>/`. The recipes of the paper runs, with every setting of the
manuscript, are in `paper_cases/burgers_nl/`.

## Steps

Run from the step folder, with the recipe of the run (`<OUT>/<step>/recipes/recipe.yml`);
`<run>` stands for `--n_feat <n> --test_solves false --aug false`.

| Step | Commands | Outputs (in `<OUT>/<step>/`) |
|---|---|---|
| 1. Full-model solves | `python gen_features.py <recipe>`, `python plot_solutions.py <recipe>` | `data_features/features.npz` (train then validation solves, their local features; failed `xi` recorded), `data_features/solutions.png` |
| 2. Split | `python data_split.py <recipe>` | `data_splits/N_feat_<n>/{train,test,val}.npz` |
| 3. Embedding | `python hpo.py <recipe> <run>` (if `N_TRIALS` >= 1), `python train.py <recipe> <run>` | `hpo/<run>/` (`best_params.json`, Optuna study), `models/<run>/` (`model_best.pt`, `test_loss.csv` with `L` and `L_inf`, `run.json`) |
| 4. Validation | `python metrics.py <recipe> <run>`, `python fig_test_loss.py <recipe> <run>` | `metrics/<run>.json` (`L`, `L_inf` on validation `xi` x validation features), `figures/test_loss_<run>.{pdf,png}` |
| 5. Propagation | `python propagate_reference.py <recipe>`, then `python propagate_embedded.py <recipe> <run>`, `python metrics_propagation.py <recipe> <run>`, `python fig_pdfs.py <recipe> <run>`, `python fig_corner.py <recipe> <run>` | `propagation/{full_A,full_B,collapsed,embedded_<run>}.npz`, `propagation_metrics/<run>.json` (W1 and moment errors per QoI), `figures/pdfs_<run>`, `figures/corner_<run>` |

## What is computed

- Training: `num_steps_adam` Adamax steps over the training features,
  whatever their number (new `xi` drawn from `p_xi` at every step), then
  `num_steps_lbfgs` LBFGS steps on a fixed pool of `n_xi_lbfgs` (256) `xi` and at most
  `lbfgs_num_data` (10000) training features: a random subset, synthetic
  points included with augmentation, when there are more. The test loss uses a
  separate fixed pool of `n_xi_test` (1024) `xi`, all of them for every test batch, so it
  is deterministic; the model with the lowest test loss is `model_best.pt`
  and the HPO minimizes it. After every epoch and LBFGS step,
  `test_loss.csv` records the test loss, with `L` (`unweighted_mse_out`)
  and `L_inf` (`unweighted_linf_out`) on all test `xi` x all test features.
- Normalization: the chi term of the training loss is divided by
  `E_s[Var_xi(chi)]` (variance of `chi` over the fixed LBFGS `xi`, averaged
  over the recorded training features; in `run.json`), so a loss of 1 is about
  that of an embedding that ignores `xi`; the recipe weight is 1. The encoder
  standardizes `xi` with the mean and standard deviation of `p_xi` (an
  unbounded decoder destandardizes its output); these moments are buffers of
  the model, saved in its checkpoints.
- HPO (`N_TRIALS` trials, none by default; resumable, no pruning; the first
  trial uses the best hyperparameters found on HPC; each trial's value is the test
  loss of its `model_best.pt`): first hidden-layer width and number of hidden
  layers (widths halve at each layer, tanh), batch sizes of the features and
  of `xi`, learning rate.
- Validation (step 4): `L` and `L_inf` on 1000 new `xi` x the features of the
  validation solves (`n_val_solves`), also in the shock region (JSON only).
- Propagation (step 5): two independent ensembles of `n_propagation_samples` `xi`, A and B. All
  errors (W1 and moment errors per QoI) are against the full model on B:
  the full model on A gives the MC noise floor (minimal error), the
  collapsed input (one solve at the mean `xi`) the maximal error, and the
  embedded model runs on `xi'' = g_dagger(g(xi_A))`. The per-run JSON reports W1 and the fraction that places the
  embedding W1 between the floor (0) and the collapsed input (1). The moment errors are in the per-run JSON only (the
  collapsed input can have a smaller mean error than the floor, so they have
  no fraction). Also in the JSON: coverage of the visited features against
  the recorded and augmented training features, failed solves, shock-width
  diagnostics.

## Notes

- `train.py` stops if `models/<run>` exists: use a new `OUT` or `CLEAN=1`.
- Training is on the CPU by default (`enable_mps`, `enable_cuda` in the
  training recipe).
- On macOS, `import funnelup` sets `KMP_DUPLICATE_LIB_OK=TRUE` (torch and the
  CVODE solver each ship an OpenMP runtime).
- To redo the paper runs, see `paper_cases/README.md`.
