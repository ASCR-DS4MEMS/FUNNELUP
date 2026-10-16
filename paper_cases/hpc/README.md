# Reruns on an HPC system

`script_rerun.sh` runs `paper_cases/rerun.py` (see `paper_cases/README.md`)
in one Slurm job on one node (104 cores on Kestrel). Edit its `#SBATCH`
lines (account, time) and the conda environment, then, from the repository
root:

    mkdir -p paper_cases/hpc/logs
    sbatch paper_cases/hpc/script_rerun.sh <case> --tag <tag> --mode <mode> [options]

The data and results (`paper_cases/data_resources/`) must be on the HPC
system for the modes `retrain` and `hpo` (they read the stored features and
splits); copy them with the `rsync` command of
`paper_cases/data_resources/README.md`, and copy the rerun folders
(`data_resources/<case>/reruns/<tag>/`) back the same way.

## Times of the original campaign (Kestrel, 2026-10)

The stored results were computed with these jobs (one run = HPO of 50
trials, training, metrics and propagation):

| Case | Runs | Time | Parallelism |
|---|---|---|---|
| Lorenz 63, Burgers (each) | 16 | ~31-33 h serial (~2 h per run, HPO included) | 8 torch threads per run; `-j` runs several runs at a time |
| SA channel | 27 | solves: ~45-50 s each (600 for step 1, 401 for the reference ensembles, 200 per run), parallel over the 104 cores; ~2.2 h per run (HPO of 10 processes x 10 cores) | `N_WORKERS` solves at a time, `n_hpo_workers` HPO processes |
| BNN epistemic | 1 (+ 4 analytical) | ~7 h | HPO of 10 processes x 10 cores |
| BNN epistemic + aleatoric | 1 (+ 4 analytical) | ~15 h | as above |
| BNN latent | 1 per d | ~2.5-3 h per d | as above |

Mode `retrain` takes the training time only (no HPO): ~2 min per Lorenz 63
or Burgers run on a laptop, minutes for SA and the BNN.

No `srun` job steps: starting several job steps at once failed on Kestrel
("Error configuring interconnect"); the parallel processes are started by
the scripts themselves.

Training on another machine (or another library version) reproduces the
stored runs to round-off: the loss histories agree at the first steps and
then drift apart at float32 round-off level, which the 10000 optimizer steps
amplify; the final losses and W1 agree within ~1% (checked on Lorenz 63,
N_feat = 1). Bit-for-bit reproduction needs the original hardware and
software stack.
