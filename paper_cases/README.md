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

`paper_cases/rerun.py` reruns the runs of a case without touching the
stored results: it copies the paper recipes into
`data_resources/<case>/reruns/<tag>/` (an existing tag is refused), with
the outputs there, and runs the commands of the pipeline steps. From the
repository root:

    # Retrain one run with its stored best hyperparameters, then its metrics
    # and propagation (about 2 min for Lorenz 63 or Burgers on a laptop)
    python paper_cases/rerun.py lorenz63_lin --tag check --mode retrain \
        --runs N_feat_1_test_solves_false_aug_false

    # New hyperparameter search (50 trials, or --n_trials) for every run of
    # a case, 4 runs at a time
    python paper_cases/rerun.py burgers_nl --tag new_hpo --mode hpo -j 4

    # Everything from new full-model solves; SA solves 8 at a time
    N_WORKERS=8 python paper_cases/rerun.py sa_channel --tag full --mode full

| Option | Meaning |
|---|---|
| `--mode retrain` | train with `3.train/best_params` (no HPO), then metrics and propagation; the stored features, splits and full-model reference ensembles are reused |
| `--mode hpo` | a new HPO per run, training with its best trial, metrics and propagation |
| `--mode full` | every step, from new full-model solves (or, for the BNN, new input subsets and analytical embeddings) |
| `--runs <run> ...` | runs to redo (default: every stored run of the case, the folder names of `3.train/best_params/`) |
| `-j N` | N runs at a time (default 1: serial) |
| `--n_trials`, `--hpo_workers` | HPO trials per run and HPO processes per run (SA and BNN) |
| `--dry_run` | print the commands only |
| `N_WORKERS=<n>` (environment) | SA full-model solves n at a time (default: serial, or the tasks of a Slurm job) |

Cases: `lorenz63_lin`, `lorenz63_nl`, `burgers_lin`, `burgers_nl`,
`sa_channel`, `bnn_epistemic`, `bnn_aleatoric`, `bnn_epistemic_latent`. The
outputs of a rerun (`3.train/models`, `4.metrics/metrics`,
`5.propagation/propagation`, figures, tables, `logs/`, and `rerun.json` with
the command and the git commit) have the layout of the stored results; the
figure scripts take the rerun recipes
(`data_resources/<case>/reruns/<tag>/<step>/recipes/recipe.yml`) in place of
the paper recipes. On a Slurm system, see `hpc/README.md`.

A retrained model reproduces the stored one to round-off, not bit for bit,
on another machine (see `hpc/README.md`). Do not run the `run.sh` scripts of
the BNN steps directly: their recipes write to the stored results.
