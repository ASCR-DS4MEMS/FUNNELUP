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
2. When `sa_sweep` has finished: read
   `cases/sa_channel/4.metrics/metrics/val_loss_vs_d.csv` and
   `cases/sa_channel/5.propagation/propagation_metrics/propagation_vs_d.csv`,
   set `latent_dim_variations` in
   `cases/sa_channel/3.train/recipes/recipe.yml`, then
   `sbatch hpc/script_sa_variations.sh`.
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
| `sa_variations` | 15 h | 23:00 |
| `bnn_epistemic` | 7 h | 11:00 |
| `bnn_aleatoric` | 15 h | 23:00 |

## Parallelism

- Lorenz-63 and Burgers: serial, 8 torch threads.
- SA solves (step 1, step 5): one job step with all the cores
  (`srun --exact -n 1 -c 104`), one solve process per core.
- SA and BNN HPO: 10 processes per run sharing its Optuna study, each a job
  step with 10 cores (`srun --exact -n 1 -c 10`).
- `srun -n N` would start N copies of a script; `-n 1 -c N` starts one copy
  with N cores, which is what these Python scripts need.
- If the 10 HPO processes of a run start one after the other in the logs
  instead of together, the job steps are waiting for memory: add a memory
  share to the `srun` of `cases/common/hpo_parallel.sh` (e.g.
  `--mem-per-cpu=2G`).
