# Data resources of the paper cases

This folder holds the data and the results behind the manuscript figures and
tables. Only this README is in the repository: the data is kept by the
authors (locally and on the HPC system) and **is available on request**.
Without it, the code of `paper_cases/` and `demo/` can still be read and run
from scratch (new solves, training and propagation), but the stored results
cannot be re-plotted.

## Layout

The recipes of `paper_cases/<case>/<step>/recipes/recipe.yml` write to and
read from `data_resources/<case>/<step>/`, with the folder names of the
recipe keys:

| Case | Step | Contents |
|---|---|---|
| `lorenz63_{lin,nl}`, `burgers_{lin,nl}`, `sa_channel` | `1.gen_features` | `data_features/features.npz`: full-model solves (200 train, 200 test, 200 validation) and their local features |
| | `2.data_split` | `data_splits/N_feat_<n>/{train,test,val}.npz` |
| | `3.train` | `hpo/<run>/` (Optuna study `<run>.db`, `best_params.json`), `models/<run>/` (`model_best.pt` and the other checkpoints, `model_attributes.pkl`, `test_loss.csv`, `train_loss.csv`, `run.json`, `recipe.yml`) |
| | `4.metrics` | `metrics/<run>.json` (validation L and L_inf), tables, `figures/` |
| | `5.propagation` | `propagation/{full_A,full_B,collapsed,embedded_<run>}.npz` (full-model and embedded-model solutions and QoIs), `propagation_metrics/` (W1 per run, tables), `figures/` |
| `bnn_{epistemic,aleatoric}` | `1.data` | `data/features.npz`: BNN inputs and targets (subsets of the BNN dataset) |
| | `2.embed_analytical` | `embeddings/{nsr,snr,as_mean,as_mse}.npz` |
| | `3.train` | `hpo/mse/`, `models/mse/` (as above) |
| | `4.metrics` | `metrics/<method>.json`, `metrics/<method>_moments.npz`, `metrics/metrics.{csv,tex}`, `figures/` |
| `bnn_epistemic_latent` | `3.train`, `4.metrics` | the NUE (`mse`) embedding at d = 2-5, 10, 20 |
| `summary` | | `figures/solutions_*` (solution samples) |
| `bnn_utils` | | `Scaled_March16_KmeansOutput_AllCase_lrmScale_10D.npz` (BNN dataset, 881 MB), `bestLRM10D_posterior.npz` (BNN posterior, `p_xi`), `checkpoint/` (TensorFlow checkpoint of the BNN, read by `paper_cases/bnn_common/extract_posterior.py`) |

Run names: `N_feat_<n>_test_solves_<bool>_aug_<bool>` (Lorenz 63, Burgers),
`N_feat_<n>_test_solves_<bool>_aug_<none|transient>_d_<d>` (SA channel),
`mse` or `mse_d_<d>` (BNN).

Reruns write to their own folders (see `paper_cases/README.md`) and never
overwrite the stored results.

## Copying the data

From the repository root, to the HPC system (or back, swapping the two
arguments):

    rsync -av paper_cases/data_resources/ <user>@<host>:<repo>/paper_cases/data_resources/
