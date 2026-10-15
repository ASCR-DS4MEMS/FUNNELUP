#!/bin/bash
#SBATCH --account=ds4mems
#SBATCH --time=23:00:00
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
# SA channel, variations stage (estimate: 15 h): set latent_dim_variations in
# cases/sa_channel/3.train/recipes/recipe.yml first. Training (HPO of 10
# processes x 10 cores each), metrics and propagation of the 15 other runs
# 10 torch threads, as each HPO process (the parallel solves use 1 each)
export OMP_NUM_THREADS=10
cd cases/sa_channel
bash run_all.sh variations
