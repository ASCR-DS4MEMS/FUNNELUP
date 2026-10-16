# Turbulent channel flow, Spalart-Allmaras (paper runs)

chi = right-hand side of the nu_tilde equation, xi = (sigma, cb1, cb2, cw2, cw3) from 40000 MCMC posterior samples (demo/sa_channel/1.gen_features/data/posterior_samples.npz), D = 5 -> d = 1, 2, 3. The pipeline code and its documentation (steps, what is
computed) are in `demo/sa_channel/` (see `demo/sa_channel/README.md`); this folder
holds what is specific to the paper:

- `<step>/recipes/recipe.yml`: the recipes of the stored runs (paths into
  `paper_cases/data_resources/sa_channel/`);
- `3.train/best_params/<run>/best_params.json`: best hyperparameters of every
  stored run (outcome of its HPO, 50 trials);
- `5.propagation/fig_pdfs_paper.py`: the paper PDFs.

Runs (`N_feat_<n>_test_solves_<bool>_aug_<none|transient>_d_<d>`): 27 runs: N_feat = 1, 5, 10, 50 x augmentation (none, transient) x d = 1, 2, 3 without test solves, and the d sweep (d = 1, 2, 3) at N_feat = 50 with test solves.

## Paper figures and tables

From the repository root, with the stored results in
`paper_cases/data_resources/` (all of them: `bash paper_cases/make_paper_figures.sh`):

| Output | Command |
|---|---|
| Table 2 | `python demo/sa_channel/5.propagation/tab_propagation.py paper_cases/sa_channel/5.propagation/recipes/recipe.yml  # propagation_metrics/propagation_vs_d_paper.tex` |
| Fig. 10 | `python demo/sa_channel/4.metrics/fig_test_loss.py paper_cases/sa_channel/4.metrics/recipes/recipe.yml --n_feat 50 --test_solves false --aug none --latent_dim 3` |
| Fig. 11 | `python demo/sa_channel/5.propagation/fig_corner.py paper_cases/sa_channel/5.propagation/recipes/recipe.yml --n_feat 1 --test_solves false --aug none --latent_dim 3` |
| Fig. 12 | `python paper_cases/sa_channel/5.propagation/fig_pdfs_paper.py paper_cases/sa_channel/5.propagation/recipes/recipe.yml  # pdfs_vs_d_paper (top), pdfs_vs_Nfeat_paper (bottom)` |

Each script writes to the `figures` (or tables) folder of its step in
`paper_cases/data_resources/sa_channel/`. To rerun a step without overwriting the
stored results, see "Rerunning" in `paper_cases/README.md`.
