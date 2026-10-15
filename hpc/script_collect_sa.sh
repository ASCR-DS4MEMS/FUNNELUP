# Pack the SA channel results needed to make its figures and tables locally
# into results_sa_<date>.tar.gz: every step's recipes, trained models, HPO
# studies and best parameters (not the trial folders), validation metrics,
# propagation ensembles and metrics, figures, and the SA job logs; not the
# features or splits (regenerable). Run from the repository root on a login
# node, after the sa_variations jobs:
#     bash hpc/script_collect_sa.sh
# Locally, unpack into hpc_results/: tar xzf results_sa_<date>.tar.gz -C hpc_results
set -e
archive=results_sa_$(date +%Y%m%d).tar.gz
case=cases/sa_channel
paths=($case/*/recipes
       $case/3.train/models $case/3.train/hpo
       $case/4.metrics/metrics $case/4.metrics/figures
       $case/5.propagation/propagation
       $case/5.propagation/propagation_metrics
       $case/5.propagation/figures)
existing=()
for path in "${paths[@]}"; do
    if [ -e "$path" ]; then
        existing+=("$path")
    else
        echo "missing (skipped): $path"
    fi
done
tar czf $archive --exclude='trial_*' "${existing[@]}" hpc/logs/sa_*.out
echo "Saved $archive ($(du -h $archive | cut -f1))"
