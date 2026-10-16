#!/bin/bash
#SBATCH --account=ds4mems
#SBATCH --time=48:00:00
#SBATCH --job-name=rerun
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=104
#SBATCH --output=paper_cases/hpc/logs/%x-%j.out

# One rerun of a paper case on a Slurm system (written for NREL's Kestrel:
# edit the account, the time and the conda environment below). Submit from
# the repository root, with the arguments of paper_cases/rerun.py:
#     mkdir -p paper_cases/hpc/logs
#     sbatch paper_cases/hpc/script_rerun.sh <case> --tag <tag> --mode <mode> [options]
# e.g. sbatch --time=20:00:00 paper_cases/hpc/script_rerun.sh lorenz63_lin --tag new_hpo --mode hpo -j 8
# The SA solves run one process per task of the job (N_WORKERS), each with
# one thread; the HPO of the SA and BNN runs uses n_hpo_workers processes
# (recipe, 10) pinned to their own cores (demo/common/hpo_parallel.sh).
module load conda
conda activate /projects/ds4mems/mhassana/condaEnvs/funnelup_paper_clean

set -e
cd "$SLURM_SUBMIT_DIR"
test -f paper_cases/rerun.py || { echo "Submit from the repository root"; exit 1; }
echo "Cores this job may use: $(python -c 'import os; print(len(os.sched_getaffinity(0)))')"
export N_WORKERS=$SLURM_NPROCS
python paper_cases/rerun.py "$@"
