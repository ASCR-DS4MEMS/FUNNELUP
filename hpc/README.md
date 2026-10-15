# HPC campaign

Slurm jobs that run every experiment. Submit from the repository root
(`sbatch hpc/<script>`); the logs go to `hpc/logs/<job name>-<job id>.out`.
Each log starts with the number of cores the job may use (expect 104).

## Order

1. `bash hpc/submit_all.sh` submits every job except the SA variations, with
   their dependencies (no job ids to edit):
   - `script_prepare_lorenz63_burgers.sh` (steps 1-2 of the four cases);
   - after it, `script_train_<case>_test_solves_{true,false}.sh` (step 3, the
     8 runs of each half), for `lorenz63_lin`, `lorenz63_nl`, `burgers_lin`,
     `burgers_nl`;
   - after both halves of a case, `script_evaluate_<case>.sh` (steps 4-5);
   - independent: `script_sa_sweep.sh`, `script_bnn_epistemic.sh`,
     `script_bnn_aleatoric.sh`.
   - not in `submit_all.sh`, submit by hand:
     `script_bnn_epistemic_latent.sh <d>` (BNN epistemic `mse` at d = 2 to
     5, 10, 20, 40, `paper_cases/bnn_epistemic_latent`, steps 3-4, one job per d; needs
     `paper_cases/bnn_epistemic/1.data/data`).
2. When `sa_sweep` has finished: one job per d of `latent_dim_variations`
   (`demo/sa_channel/3.train/recipes/recipe.yml`, `[1, 2, 3]`), independent:
   `sbatch hpc/script_sa_variations.sh 1`, `... 2`, `... 3`. Each job runs
   HPO, training, metrics and propagation of the 8 runs at its d (n_feat 1,
   5, 10, 50 x aug none, transient, no test solves).
   Then `bash hpc/script_collect_sa.sh` (login node) writes
   `results_sa_<date>.tar.gz`.
3. When everything has finished: `bash hpc/script_collect_results.sh` (login
   node) writes `results_<date>.tar.gz` (metrics, tables, figures,
   propagation ensembles, models, HPO studies, logs) to download.

To submit by hand instead, chain with `sbatch --dependency=afterok:<job id>`
as in `submit_all.sh`.

## Times

Estimates from timings on a laptop (8 threads), times requested = 1.5 x the
estimate (at least 30 min); the jobs under 1 h run on the debug partition.
The HPC cores may be slower: compare the first logs with the estimates.

| Job | Estimate | Requested |
|---|---|---|
| `prepare_lorenz63_burgers` | 5 min | 0:30 |
| `train_lorenz63_*` (each half) | 16.5 h | 25:00 |
| `train_burgers_*` (each half) | 14.5 h | 22:00 |
| `evaluate_*` | 10 min | 0:30 |
| `sa_sweep` | 4 h | 6:00 |
| `sa_variations` (each d) | 18 h (8 runs; sweep: 6.5 h for 3) | 48:00 |
| `bnn_epistemic` | 7 h | 11:00 |
| `bnn_aleatoric` | 15 h | 23:00 |
| `bnn_epistemic_latent` (each d) | 2.5-3 h (d = 2-5) | 8:00 |

## Parallelism

- Lorenz-63 and Burgers: serial, 8 torch threads.
- SA solves (step 1, step 5): one process per task of the job
  (`SLURM_NPROCS`), each with one thread of every math library
  (`demo/common/solve_launcher.sh`).
- SA and BNN HPO: 10 processes per run sharing its Optuna study, each pinned
  with `taskset` to its own 10 cores (`demo/common/hpo_parallel.sh`); if one
  fails, the others are stopped.
- No `srun` job steps: starting several steps at once failed on Kestrel
  ("Error configuring interconnect", 2026-10-02).
