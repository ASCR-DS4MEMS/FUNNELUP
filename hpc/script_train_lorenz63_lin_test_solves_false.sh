#!/bin/bash
#SBATCH --account=ds4mems
#SBATCH --time=25:00:00
#SBATCH --job-name=train_lorenz63_lin_false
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
# Step 3 (HPO and training) of the 8 runs of lorenz63_lin with --test_solves false,
# serial (estimate: 16.5 h)
# Small networks: 8 torch threads (as in the timing estimates)
export OMP_NUM_THREADS=8
cd cases/lorenz63_lin/3.train
for n_feat in 1 5 10 50; do
    for aug in false true; do
        python hpo.py recipes/recipe.yml --n_feat $n_feat --test_solves false --aug $aug
        python train.py recipes/recipe.yml --n_feat $n_feat --test_solves false --aug $aug
    done
done
