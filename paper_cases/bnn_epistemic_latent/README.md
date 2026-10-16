# BNN case, epistemic uncertainty, embedding dimension d = 2-5, 10, 20

Counterpart of `paper_cases/bnn_epistemic` (`mse`, d = 1) at larger embedding
dimensions, to show how the errors of the predictive distribution of `chi`
(mean, std, W1) decrease with `d`. Same method, data, HPO, training settings
and metrics as `paper_cases/bnn_epistemic`; each `d` has its own HPO.

Only steps 3 and 4: the inputs (`1.data`) and the posterior are those of
`paper_cases/bnn_epistemic` (its recipes are referenced, so
`paper_cases/data_resources/bnn_epistemic/1.data/data` must exist). The dimension is a command-line argument (`--latent_dim d`); the run
of `mse` at `d` is named `mse_d_<d>` (folders `hpo/`, `models/`, files of
`metrics/` and `figures/`, in `paper_cases/data_resources/bnn_epistemic_latent/<step>/`; the
stored runs are d = 2-5, 10, 20; d = 1 is the `mse` run of `bnn_epistemic`).

## Steps

From each step folder, for one `d`:

| Step | Command | Outputs |
|---|---|---|
| 3. HPO and training | `bash run.sh <d>` (`hpo_parallel.sh recipes/recipe.yml --method mse --latent_dim <d>`, then `python train.py recipes/recipe.yml --method mse --latent_dim <d>`) | `hpo/mse_d_<d>/` (`best_params.json`), `models/mse_d_<d>/` (`model_best.pt`, `test_loss.csv`, `run.json`) |
| 4. Metrics | `bash run.sh <d>` (`metrics.py`, `fig_method.py` with `--method mse --latent_dim <d>`, then `tab_metrics.py`) | `metrics/mse_d_<d>.json`, `metrics/metrics.{csv,tex}`, `figures/` |

`tab_metrics.py recipes/recipe.yml` lists every `d` of `latent_dims`
(`[2, 3, 4, 5, 10, 20]`; n/a for the runs not done): rerun it once all the runs are
done. `d = 1` is the `mse` row of the `paper_cases/bnn_epistemic` table.
