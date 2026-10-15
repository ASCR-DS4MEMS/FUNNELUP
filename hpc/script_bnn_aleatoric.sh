#!/bin/bash
#SBATCH --account=ds4mems
#SBATCH --time=23:00:00
#SBATCH --job-name=bnn_aleatoric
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
# BNN, epistemic + aleatoric (estimate: 15 h): same steps as bnn_epistemic
# 10 torch threads, as each HPO process (the parallel solves use 1 each)
export OMP_NUM_THREADS=10
cd cases/bnn_aleatoric
bash run_all.sh
