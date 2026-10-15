#!/bin/bash
#SBATCH --account=ds4mems
#SBATCH --time=48:00:00
#SBATCH --job-name=sa_variations
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=malik.hassanaly@nlr.gov
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=104
#SBATCH --output=hpc/logs/%x-%j.out

module load conda
conda activate /projects/ds4mems/mhassana/condaEnvs/funnelup_paper_clean

# Submit from the repository root: sbatch hpc/<script>
set -e
cd "$SLURM_SUBMIT_DIR"
test -d cases || { echo "Submit from the repository root"; exit 1; }
echo "Cores this job may use: $(python -c 'import os; print(len(os.sched_getaffinity(0)))')"
# SA channel, variations stage at one d: sbatch hpc/script_sa_variations.sh <d>
# (one job per d of latent_dim_variations, cases/sa_channel/3.train/recipes/
# recipe.yml; the jobs are independent). Training, metrics and propagation
# of the runs at that d other than the sweep run: n_feat 1, 5, 10, 50 x aug
# none, transient x variations_test_solves ([false]), 8 runs, each with its
# own HPO (hpo_from_sweep: false; 10 processes x 10 cores). Estimate: the
# sweep took 6 h 30 min for 3 runs, so ~2.2 h per run, ~18 h per job
d=$1
test -n "$d" || { echo "Usage: sbatch hpc/script_sa_variations.sh <d>"; exit 1; }
echo "Latent dimension d = $d"
# 10 torch threads, as each HPO process (the parallel solves use 1 each)
export OMP_NUM_THREADS=10
cd cases/sa_channel
(cd 3.train && bash run.sh variations $d)
(cd 4.metrics && bash run.sh variations $d)
(cd 5.propagation && bash run.sh variations $d)
