# Source this file to set SOLVE_LAUNCHER, the prefix of the commands of the
# parallel solve scripts (SA): in a Slurm job, one job step (srun --exact)
# with all the cores of the job (SLURM_NPROCS), in which the script starts one
# solve process per core (SLURM_CPUS_PER_TASK); outside Slurm, nothing (the
# script runs serially).
if [ -n "$SLURM_JOB_ID" ]; then
    # One thread per solve process (SLURM_CPUS_PER_TASK processes)
    SOLVE_LAUNCHER="srun --exact -n 1 -c $SLURM_NPROCS --export=ALL,OMP_NUM_THREADS=1"
else
    SOLVE_LAUNCHER=""
fi
