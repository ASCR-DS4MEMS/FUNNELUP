# Lorenz-63 case, nonlinear closure

Lorenz-63 system with a closure term `(w1 * w2) * y` added to dy/dt (the
intermediate quantity `chi`), `xi = (w1, w2) ~ U(0, 0.25)^2`, from
`(x, y, z) = (1, 1, 1)` over `t in [0, 15]` (`NonLinear_L63_Simulator` in
`funnelup/simulators/lorenz63.py`, CVODE). The embedding compresses `xi` (D = 2)
to d = 1. The features are y along the trajectory, at 301 equally spaced
times (`compute_feature_parameters`); the QoIs are computed by
`qoi_lorenz63` in `cases/common/qoi.py`.

QoIs: x, y and z at the times `tau in {1, 2, 5, 10, 15}` (15 QoIs). The
system is unsteady and chaotic: the error bound of the paper grows with
time, so W1 is reported against tau.

## Runs

A training run is identified by three command-line arguments:

- `--n_feat <n>`: number of train full-model solves (and of test solves),
  one of `n_feat_list` of `2.data_split` (`[1, 5, 10, 50]`);
- `--test_solves true|false`: test features from `n_feat` separate test
  solves (embedding cost `2 * n_feat` solves), or test features = train
  features (cost `n_feat` solves; without `--aug true` the test features
  are the whole training set);
- `--aug true|false`: append 4 times as many synthetic training points as
  recorded ones (recorded points plus uniform noise of half-width
  `0.5 * range`).

Its outputs are named `N_feat_<n>_test_solves_<bool>_aug_<bool>`.

## Steps

Each step folder holds its scripts, `recipes/recipe.yml` and `run.sh`. Paths
in a recipe are relative to its step folder. Run every command from its
step folder; `<run>` stands for `--n_feat <n> --test_solves <bool> --aug
<bool>`.

| Step | Commands | Output |
|---|---|---|
| 1. Full-model solves | `python gen_features.py recipes/recipe.yml` | `data_features/features.npz` (200 train, 200 test, 200 val successful solves, in this order; trajectories and y features; failed `xi` recorded) |
| 2. Data split | `python data_split.py recipes/recipe.yml` | `data_splits/N_feat_<n>/{train,test,val}.npz` |
| 3. HPO and training | `python hpo.py recipes/recipe.yml <run>` then `python train.py recipes/recipe.yml <run>` | `hpo/<name>/` (sqlite study, `best_params.json`), `models/<name>/` (`model_best.pt`, `test_loss.csv` with `L` and `L_inf`, `run.json`) |
| 4. Validation metrics | `python metrics.py recipes/recipe.yml <run>`, then `python tab_val_loss.py recipes/recipe.yml` and `python fig_test_loss.py recipes/recipe.yml --n_feat 50 --test_solves true --aug false` | `metrics/<name>.json`, `metrics/val_loss_test_solves_<bool>_aug_<bool>.{csv,tex}` (4 tables), `figures/test_loss_<name>.{pdf,png}` |
| 5. Propagation | `python propagate_reference.py recipes/recipe.yml` (once), then `python propagate_embedded.py recipes/recipe.yml <run>`, `python metrics_propagation.py recipes/recipe.yml <run>` and `python fig_pdfs.py recipes/recipe.yml <run>`, `python fig_corner.py recipes/recipe.yml <run>` and `python fig_w1_tau.py recipes/recipe.yml <run>`, then `python tab_propagation.py recipes/recipe.yml` | `propagation/{full_A,full_B,collapsed,embedded_<name>}.npz`, `propagation_metrics/<name>.json`, `propagation_metrics/propagation_test_solves_<bool>_aug_<bool>.{csv,tex}` (4 tables), `figures/w1_tau_<name>.{pdf,png}` (W1 of the embedding, noise floor and collapsed input vs tau, log scale), `figures/pdfs_<name>.{pdf,png}` (QoI PDFs at `pdf_taus` = 1 and 15: full and embedded models on A), `figures/corner_<name>.{pdf,png}` (corner plots of `xi` and `xi''`); paper: `python fig_pdfs_paper.py recipes/recipe.yml` writes `figures/pdfs_vs_Nfeat_paper.{pdf,png}` (full model in black, embedded at N_feat = `paper_pdf_n_feat_list` (1, 5, 10, 50) in blue, green, cyan, red, alpha 0.5; no test solves, no augmentation; tau of `paper_pdf_taus` (15)) |

Everything in sequence: `bash run_all.sh`.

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
- HPO (`n_trials` = 50 trials, resumable, no pruning; each trial's value is the test
  loss of its `model_best.pt`): first hidden-layer width and number of hidden
  layers (widths halve at each layer, tanh), batch sizes of the features and
  of `xi`, learning rate.
- Validation (step 4): `L` and `L_inf` on 1000 new `xi` x the features of the
  200 val solves. One table per
  (test_solves, aug) pair; its `N_feat` column counts all the solves used,
  test solves included (2 n_feat with separate test solves).
- Propagation (step 5): two independent ensembles of 200 `xi`, A and B. All
  errors (W1 and moment errors per QoI) are against the full model on B:
  the full model on A gives the MC noise floor (minimal error), the
  collapsed input (one solve at the mean `xi`) the maximal error, and the
  embedded model runs on `xi'' = g_dagger(g(xi_A))`. One table per
  (test_solves, aug) pair reports, for each QoI, the fraction (in percent)
  that places the embedding W1 between the floor (0) and the collapsed input
  (100); the W1 values are in the W1-vs-tau figure. The moment errors are in the per-run JSON only (the
  collapsed input can have a smaller mean error than the floor, so they have
  no fraction). Also in the JSON: coverage of the visited features against
  the recorded and augmented training features, failed solves.

## HPC notes

- Steps 3, 4 and 5 (`propagate_embedded.py`, `metrics_propagation.py`) are
  independent across runs: submit them as separate jobs. Step 4 needs step 3
  of the same run; step 5 needs step 3 and `propagate_reference.py`.
- `train.py` stops if `models/<name>` exists; remove or rename old runs first.
- Training is on the CPU by default (`enable_mps`, `enable_cuda` in the
  training recipe) for reproducible runs.
- On macOS, importing torch and the CVODE solver in one process can abort
  with `OMP: Error #15`; `KMP_DUPLICATE_LIB_OK=TRUE` works around it. Not an
  issue on Linux.
