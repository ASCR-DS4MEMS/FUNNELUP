#!/bin/bash
#SBATCH --account=ds4mems
#SBATCH --time=08:00:00
#SBATCH --job-name=bnn_epistemic_latent
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=malik.hassanaly@nlr.gov
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=104
#SBATCH --output=hpc/logs/%x-%j.out

module load conda
conda activate /projects/ds4mems/mhassana/condaEnvs/funnelup_paper_clean

# Submit from the repository root: sbatch hpc/<script> <d>
# (d: embedding dimension, e.g. 2 to 5, 10, 20, 40; one job per d)
set -e
cd "$SLURM_SUBMIT_DIR"
test -d cases || { echo "Submit from the repository root"; exit 1; }
d=$1
[[ "$d" =~ ^[1-9][0-9]*$ ]] || { echo "Usage: sbatch hpc/script_bnn_epistemic_latent.sh <d>"; exit 1; }
test -f paper_cases/bnn_epistemic/1.data/data/features.npz || { echo "paper_cases/bnn_epistemic/1.data/data is missing"; exit 1; }
echo "Cores this job may use: $(python -c 'import os; print(len(os.sched_getaffinity(0)))')"
# BNN, epistemic, mse at embedding dimension d (steps 3-4 only, inputs of
# bnn_epistemic): HPO (10 processes x 10 cores) and training, metrics and
# figures, then the table of the runs found (estimate: 3-4 h, as mse at d = 1)
# 10 torch threads, as each HPO process
export OMP_NUM_THREADS=10
cd paper_cases/bnn_epistemic_latent
(cd 3.train && bash run.sh $d)
(cd 4.metrics && bash run.sh $d)
