# Paper cases

Everything needed to reproduce Sec. 5 of the manuscript "Neural uncertainty
embedding": the recipes of every run, the best hyperparameters, the scripts
of the paper figures and tables, and (in `data_resources/`, not in the
repository, see its README) the stored data and results.

- The pipeline code of the Lorenz 63, Burgers and SA channel cases is in
  `demo/<case>/` (steps `1.gen_features` to `5.propagation`); the folders
  `paper_cases/<case>/` hold the recipes of the paper runs, which point to
  `data_resources/`, and the paper-only scripts.
- The BNN cases (`bnn_epistemic`, `bnn_aleatoric`, `bnn_epistemic_latent`)
  have their whole pipeline here, with shared code in `bnn_common/`.
- `summary/` makes the solution-sample figures and the table of the cases.

## Manuscript figures and tables

With the stored results in `data_resources/`, from the repository root:

    bash paper_cases/make_paper_figures.sh

(about 2 min). Each script writes to the figures and tables folders of its
step (`data_resources/<case>/<step>/`); the files of the manuscript are then
copied to `data_resources/paper_figures/`:

| Manuscript | Case | Run(s) | Script | File in `paper_figures/` |
|---|---|---|---|---|
| Fig. 1 | Lorenz 63 | full model, ensemble A | `summary/fig_solutions.py` | `fig01_solutions_lorenz63.pdf` |
| Fig. 2 | Lorenz 63 | N_feat = 50 | `demo/<case>/4.metrics/fig_test_loss.py` | `fig02_test_loss_lorenz63_{lin,nl}.pdf` |
| Fig. 3 | Lorenz 63 | N_feat = 1 | `demo/<case>/5.propagation/fig_corner.py` | `fig03_corner_lorenz63_{lin,nl}.pdf` |
| Fig. 4 (top) | Lorenz 63 | N_feat = 1, 5, 10, 50 | `<case>/5.propagation/fig_pdfs_paper.py` | `fig04_pdfs_lorenz63_{lin,nl}.pdf` |
| Fig. 4 (bottom) | Lorenz 63 | N_feat = 1 | `demo/<case>/5.propagation/fig_w1_tau.py` | `fig04_w1_tau_lorenz63_{lin,nl}.pdf` |
| Fig. 5 | Burgers | full model, ensemble A | `summary/fig_solutions.py` | `fig05_solutions_burgers.pdf` |
| Fig. 6 | Burgers | N_feat = 50 | `demo/<case>/4.metrics/fig_test_loss.py` | `fig06_test_loss_burgers_{lin,nl}.pdf` |
| Fig. 7 | Burgers | N_feat = 1 | `demo/<case>/5.propagation/fig_corner.py` | `fig07_corner_burgers_{lin,nl}.pdf` |
| Fig. 8 | Burgers | N_feat = 1, 5, 10, 50 | `<case>/5.propagation/fig_pdfs_paper.py` | `fig08_pdfs_burgers_{lin,nl}.pdf` |
| Fig. 9 | SA channel | full model, ensemble A | `summary/fig_solutions.py` | `fig09_solutions_sa.pdf` |
| Table 2 | SA channel | N_feat = 1, d = 1, 2, 3 | `demo/sa_channel/5.propagation/tab_propagation.py` | `tab02_sa_vs_d.tex` |
| Fig. 10 | SA channel | N_feat = 50, d = 3 | `demo/sa_channel/4.metrics/fig_test_loss.py` | `fig10_test_loss_sa.pdf` |
| Fig. 11 | SA channel | N_feat = 1, d = 3 | `demo/sa_channel/5.propagation/fig_corner.py` | `fig11_corner_sa.pdf` |
| Fig. 12 | SA channel | top: N_feat = 1, d = 1, 2, 3; bottom: N_feat = 1, 5, 10, 50, d = 3 | `sa_channel/5.propagation/fig_pdfs_paper.py` | `fig12_pdfs_vs_d_sa.pdf`, `fig12_pdfs_vs_Nfeat_sa.pdf` |
| Table 3 | BNN, epistemic | NUE (`mse`), AS-Mean, AS-MSE, NSR, SNR | `bnn_epistemic/4.metrics/tab_metrics.py` | `tab03_bnn_epistemic.tex` |
| Fig. 13 | BNN, epistemic | NUE, AS-MSE | `bnn_epistemic/4.metrics/fig_parity_paper.py`, `fig_directions_paper.py` | `fig13_parity_std_bnn_epistemic.pdf`, `fig13_directions_bnn_epistemic.pdf` |
| Table 4 | BNN, epistemic + aleatoric | as Table 3 | `bnn_aleatoric/4.metrics/tab_metrics.py` | `tab04_bnn_aleatoric.tex` |

All the Lorenz 63, Burgers and SA runs of the paper are without test solves
(the test loss uses the training features) and without augmentation. Table 1
(hyperparameter search space) is `sample_hyperparameters` in
`demo/common/hpo.py`. The script of each figure can also be run alone, with
the same arguments (see `make_paper_figures.sh`), to adjust a figure.

## What is stored

Per case, `paper_cases/<case>/<step>/recipes/recipe.yml` are the recipes the
stored results were computed with (paths into `data_resources/`), and
`paper_cases/<case>/3.train/best_params/<run>/best_params.json` the best
hyperparameters of every stored run (the outcome of its HPO, 50 trials).
`data_resources/` holds every run, not only those of the figures: Lorenz 63
and Burgers, N_feat = 1, 5, 10, 50 with and without test solves and
augmentation; SA, N_feat = 1, 5, 10, 50 at d = 1, 2, 3 without test solves,
without augmentation and with transient states, and the d sweep at
N_feat = 50 with test solves; BNN, NUE and the four baselines, and NUE at
d = 2-5, 10, 20.

## Rerunning

The scripts of `make_paper_figures.sh` only read the stored results. To
retrain a model, redo an HPO or rerun a whole case, use the rerun tool
(`paper_cases/rerun.py`, see below), which writes to new folders and never
overwrites the stored results. Do not run the `run.sh` scripts of the BNN
steps directly: their recipes write to the stored results.
