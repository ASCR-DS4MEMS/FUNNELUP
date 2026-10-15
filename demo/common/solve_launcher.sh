# Source this file to set SOLVE_LAUNCHER
# The script starts one solve process per task of the job (SLURM_NPROCS);
# each process gets one thread of every math library so 104 processes dont run 104 threads each.
if [ -n "$SLURM_JOB_ID" ]; then
    SOLVE_LAUNCHER="env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1"
else
    SOLVE_LAUNCHER=""
fi
