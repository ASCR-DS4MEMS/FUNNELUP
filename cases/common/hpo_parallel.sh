# Start n_hpo_workers (training recipe) hpo.py processes for one run, sharing
# its Optuna study, each with an equal share of the cores (SLURM_NPROCS, or
# all the cores of the machine), and wait for all of them; fail if one fails.
# In a Slurm job, each process is a job step (srun --exact) pinned to its
# cores; outside Slurm, a plain background process.
# Usage, from a 3.train folder:
#     bash ../../common/hpo_parallel.sh recipes/recipe.yml <run arguments>
set -e
recipe=$1
n_workers=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['n_hpo_workers'])" $recipe)
n_cores=${SLURM_NPROCS:-$(python -c "import os; print(os.cpu_count())")}
n_threads=$((n_cores / n_workers))
if [ $n_threads -lt 1 ]; then
    n_threads=1
fi
echo "HPO: $n_workers processes x $n_threads threads"
pids=()
if [ -n "$SLURM_JOB_ID" ]; then
    launcher="srun --exact -n 1 -c $n_threads"
else
    launcher=""
fi
for i_worker in $(seq 1 $n_workers); do
    OMP_NUM_THREADS=$n_threads $launcher python hpo.py "$@" &
    pids+=($!)
    # Stagger the starts: the first process creates the sqlite study
    sleep 2
done
status=0
for pid in "${pids[@]}"; do
    wait $pid || status=1
done
exit $status
