#!/bin/bash
#SBATCH --account=ds4mems
#SBATCH --time=00:30:00
#SBATCH --partition=debug
#SBATCH --job-name=prepare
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
# Steps 1 and 2 of the Lorenz-63 and Burgers cases (estimate: 5 min)
for case in lorenz63_lin lorenz63_nl burgers_lin burgers_nl; do
    (cd cases/$case/1.gen_features && bash run.sh)
    (cd cases/$case/2.data_split && bash run.sh)
done
