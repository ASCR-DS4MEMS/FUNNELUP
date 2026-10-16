# BNN case, epistemic and aleatoric uncertainty

A static application of the embedding, outside the theory of Sec. 4: there is
no state equation and no forward model to propagate through. The intermediate
quantity `chi` is the output of a Bayesian neural network with a mean head
and an aleatoric (sigma) head sharing their hidden layers (bestLRM10D, 10
inputs, 4 hidden layers of 20; `BNN_CHI_ALE` in
`funnelup/functions/bnn_chi_ale.py`): `chi = mu_phys + w_ale *
softplus(sigma_head) / OTPT_SCALE`. The uncertain input `xi` has D = 1523
parameters (shared hidden weights 1480, mu-head and sigma-head output layers
21 each, `w_ale`), with a mean-field Gaussian (`make_joint_posterior`; `w_ale
~ N(0, 1)`) built from `paper_cases/data_resources/bnn_utils/bestLRM10D_posterior.npz`; the features are the network inputs
(`paper_cases/data_resources/bnn_utils/Scaled_March16_KmeansOutput_AllCase_lrmScale_10D.npz`, 881 MB, not
committed). Every method embeds `xi` into d = 1.

Methods (same metrics for all; each yields `xi''`):

- `nsr`, `snr`: keep the parameter with the largest noise-to-signal
  (`sigma / |mu|`) or signal-to-noise (`|mu| / sigma`) ratio; `xi'' = mu`
  except that parameter (`nsr` keeps `w_ale`, whose mean is 0);
- `as_<scalarization>`: active subspace, `xi'' = mu + W W^T (xi - mu)`, with
  `W` the leading eigenvector of the covariance of the gradients of a
  scalarization of the output over all the training inputs (the same as
  the learned embeddings), for 2000 draws of `xi`: the mean (`as_mean`) or
  the mean squared error against the data (`as_mse`);
- `mse`: encoder/decoder trained with the loss `L` (unbounded decoder).

## Steps

Each step folder holds its scripts, `recipes/recipe.yml` and `run.sh`. Paths
in a recipe are relative to its step folder; the outputs of step `<step>` are
in `paper_cases/data_resources/<case>/<step>/` (the stored results, see
`paper_cases/data_resources/README.md`). Run every command from its step
folder; `<method>` is one of the methods above.

| Step | Commands | Output |
|---|---|---|
| 1. Input subsets | `python data.py recipes/recipe.yml` | `data/features.npz`: 1M rows of Xtrain (train), 100k (test) and 100k (validation) disjoint rows of Xtest |
| 2. Analytical embeddings (about 30 min) | `python embed.py recipes/recipe.yml` | `embeddings/{nsr,snr,as_<scalarization>}.npz` |
| 3. HPO and training | `python hpo.py recipes/recipe.yml --method mse`, then `python train.py recipes/recipe.yml --method ...` | `hpo/<method>/`, `models/<method>/` (`model_best.pt`, `test_loss.csv`, `run.json`) |
| 4. Metrics and figures | `python metrics.py recipes/recipe.yml --method <method>` and `python fig_method.py recipes/recipe.yml --method <method>`, then `python fig_active_subspace.py recipes/recipe.yml` `python tab_metrics.py recipes/recipe.yml` and `python fig_parity_paper.py recipes/recipe.yml` | `metrics/<method>.json`, `metrics/<method>_moments.npz`, `metrics/metrics.csv` (one row per method plus the noise floor: L, L_inf, absolute and relative errors), `metrics/metrics.tex` (paper table: relative MSE (%) of the mean and std of chi, W1; NUE, AS-Mean, AS-MSE, NSR, SNR), `figures/parity_{mean,std}_paper` (paper: NUE and the baseline of `parity_baselines` with the lowest W1, side by side), `figures/parity_<method>`, `figures/conditional_<method>_{mean,std}` (vs each of the 10 inputs), `figures/parameters_<method>` (mean, KL and NSR per parameter), `figures/active_subspace_{eigenvalues,directions}` |

Everything in sequence: `bash run_all.sh`. **The recipes write to the stored
results**: the paper outputs only read them (`bash
paper_cases/make_paper_figures.sh`); to rerun a step, use the rerun tool of
`paper_cases/README.md`, which writes elsewhere.

## What is computed

- Training (learned methods): as in the other cases (HPO of 50 trials,
  10000 Adam steps with new `xi` at every step, then 1000 LBFGS steps), with
  smaller pools because a test-loss evaluation on 100k inputs x 1024 `xi`
  takes about 17 s: test loss on 10k test inputs x 256 `xi`, LBFGS on 1000
  train inputs x 256 `xi`. Loss weights `[0, 1]`, see below.
- Normalization: the chi term of the training loss is divided by
  `E_s[Var_xi(chi)]` (variance of `chi` over the fixed LBFGS `xi`, averaged
  over the recorded training features; in `run.json`), so a loss of 1 is about
  that of an embedding that ignores `xi`; the recipe weight is 1. The encoder
  standardizes `xi` with the mean and standard deviation of `p_xi` (an
  unbounded decoder destandardizes its output); these moments are buffers of
  the model, saved in its checkpoints.
- `L` and `L_inf` (step 4): 1000 new `xi` x the 100k validation inputs,
  `chi(s, xi)` vs `chi(s, xi'')` (same definitions as `compute_test_loss`).
- Predictive distribution of `chi` at each input `x`: two independent
  ensembles A and B of 1000 `xi`. At each of the first 1000 validation inputs,
  the squared error of the mean over `xi`, the squared error of the standard
  deviation over `xi` and W1 between the samples of `chi(x, .)`, averaged over
  `x`; noise floor = A vs B, embedding = `xi''(A)` vs B. The figures use the
  mean and standard deviation over B and `xi''(A)` at all 100k validation
  inputs.

## Notes

- `train.py` stops if `models/<method>` exists; remove or rename old runs
  first.
- `data/features.npz` (110 MB) is regenerated by step 1 in seconds; do not
  commit it.
