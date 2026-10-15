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
# BNN, epistemic + aleatoric: same steps as bnn_epistemic (estimate for
# steps 3-4: 15 h)
# 10 torch threads, as each HPO process
export OMP_NUM_THREADS=10
cd paper_cases/bnn_aleatoric
# Done on 2026-10-02 (job 18881403): input subsets and analytical embeddings
# (cd 1.data && bash run.sh)
# (cd 2.embed_analytical && bash run.sh)
(cd 3.train && bash run.sh)
(cd 4.metrics && bash run.sh)
