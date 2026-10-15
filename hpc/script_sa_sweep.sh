#!/bin/bash
#SBATCH --account=ds4mems
#SBATCH --time=06:00:00
#SBATCH --job-name=sa_sweep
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
# SA channel, sweep stage (estimate: 4 h): parallel full-model solves (one
# job step with the 104 cores), splits, then the d = 1, 2, 3 runs (HPO of 10
# processes x 10 cores each), their metrics and propagation
# 10 torch threads, as each HPO process (the parallel solves use 1 each)
export OMP_NUM_THREADS=10
cd cases/sa_channel
bash run_all.sh sweep
