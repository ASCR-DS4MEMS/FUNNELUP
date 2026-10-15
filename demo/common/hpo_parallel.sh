# Start n_hpo_workers for one run, sharing the same Optuna study
# if one fails, stop the others and fail.
# Each process is pinned to its set with taskset (Linux) and uses as many torch threads.
set -e
recipe=$1
n_workers=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['n_hpo_workers'])" $recipe)
# Cores this process may use (empty on macOS: no CPU affinity)
cores=($(python -c "import os; print(' '.join(str(c) for c in sorted(os.sched_getaffinity(0))) if hasattr(os, 'sched_getaffinity') else '')"))
if [ ${#cores[@]} -gt 0 ]; then
    n_cores=${#cores[@]}
else
    n_cores=$(python -c "import os; print(os.cpu_count())")
fi
n_threads=$((n_cores / n_workers))
if [ $n_threads -lt 1 ]; then
    n_threads=1
fi
echo "HPO: $n_workers processes x $n_threads threads"
pids=()
for i_worker in $(seq 0 $((n_workers - 1))); do
    if [ ${#cores[@]} -gt 0 ] && command -v taskset > /dev/null; then
        worker_cores=$(IFS=,; echo "${cores[*]:$((i_worker * n_threads)):$n_threads}")
        launcher="taskset -c $worker_cores"
        echo "HPO process $i_worker on cores $worker_cores"
    else
        launcher=""
    fi
    OMP_NUM_THREADS=$n_threads $launcher python hpo.py "$@" &
    pids+=($!)
    # Stagger the starts: the first process creates the sqlite study
    sleep 2
done
# Every 30 s, collect the processes that have finished; at the first failure,
# stop the others instead of waiting for them
running=("${pids[@]}")
while [ ${#running[@]} -gt 0 ]; do
    sleep 30
    still_running=()
    for pid in "${running[@]}"; do
        if kill -0 $pid 2> /dev/null; then
            still_running+=($pid)
        elif ! wait $pid; then
            echo "HPO process $pid failed: stopping the others"
            kill "${pids[@]}" 2> /dev/null || true
            exit 1
        fi
    done
    running=("${still_running[@]}")
done
