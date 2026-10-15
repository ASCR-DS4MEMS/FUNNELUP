#!/bin/bash
#SBATCH --account=ds4mems
#SBATCH --time=00:30:00
#SBATCH --partition=debug
#SBATCH --job-name=evaluate_lorenz63_lin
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
# Steps 4 (validation metrics, tables, figures) and 5 (propagation, tables,
# figures) of every run of lorenz63_lin (estimate: 10 min)
export OMP_NUM_THREADS=8
(cd cases/lorenz63_lin/4.metrics && bash run.sh)
(cd cases/lorenz63_lin/5.propagation && bash run.sh)
