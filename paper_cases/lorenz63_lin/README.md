# Lorenz 63, linear closure (paper runs)

chi = (xi_1 + xi_2) y, xi ~ U(0, 0.25)^2, D = 2 -> d = 1. The pipeline code and its documentation (steps, what is
computed) are in `demo/lorenz63_lin/` (see `demo/lorenz63_lin/README.md`); this folder
holds what is specific to the paper:

- `<step>/recipes/recipe.yml`: the recipes of the stored runs (paths into
  `paper_cases/data_resources/lorenz63_lin/`);
- `3.train/best_params/<run>/best_params.json`: best hyperparameters of every
  stored run (outcome of its HPO, 50 trials);
- `5.propagation/fig_pdfs_paper.py`: the paper PDFs.

Runs (`N_feat_<n>_test_solves_<bool>_aug_<bool>`): 16 runs: N_feat = 1, 5, 10, 50 x test solves (true, false) x augmentation (true, false).

## Paper figures and tables

From the repository root, with the stored results in
`paper_cases/data_resources/` (all of them: `bash paper_cases/make_paper_figures.sh`):

| Output | Command |
|---|---|
| Fig. 2 (left) | `python demo/lorenz63_lin/4.metrics/fig_test_loss.py paper_cases/lorenz63_lin/4.metrics/recipes/recipe.yml --n_feat 50 --test_solves false --aug false` |
| Fig. 3 (a) | `python demo/lorenz63_lin/5.propagation/fig_corner.py paper_cases/lorenz63_lin/5.propagation/recipes/recipe.yml --n_feat 1 --test_solves false --aug false` |
| Fig. 4 (a), top | `python paper_cases/lorenz63_lin/5.propagation/fig_pdfs_paper.py paper_cases/lorenz63_lin/5.propagation/recipes/recipe.yml` |
| Fig. 4 (a), bottom | `python demo/lorenz63_lin/5.propagation/fig_w1_tau.py paper_cases/lorenz63_lin/5.propagation/recipes/recipe.yml --n_feat 1 --test_solves false --aug false` |

Each script writes to the `figures` (or tables) folder of its step in
`paper_cases/data_resources/lorenz63_lin/`. To rerun a step without overwriting the
stored results, see "Rerunning" in `paper_cases/README.md`.
