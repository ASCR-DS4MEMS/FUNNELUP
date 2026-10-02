# Pack the results needed to make the figures and tables locally into
# results_<date>.tar.gz (metrics, tables, figures, propagation ensembles,
# trained models and their logs, analytical embeddings), without the large
# regenerable inputs (features, splits, BNN input subsets) or the HPO trial
# folders. Run from the repository root on a login node:
#     bash hpc/script_collect_results.sh
set -e
archive=results_$(date +%Y%m%d).tar.gz
paths=()
for case in lorenz63_lin lorenz63_nl burgers_lin burgers_nl sa_channel; do
    paths+=(cases/$case/1.gen_features/data_features/solutions.png
            cases/$case/3.train/models cases/$case/3.train/hpo
            cases/$case/4.metrics/metrics cases/$case/4.metrics/figures
            cases/$case/5.propagation/propagation
            cases/$case/5.propagation/propagation_metrics
            cases/$case/5.propagation/figures)
done
for case in bnn_epistemic bnn_aleatoric; do
    paths+=(cases/$case/2.embed_analytical/embeddings
            cases/$case/3.train/models cases/$case/3.train/hpo
            cases/$case/4.metrics/metrics cases/$case/4.metrics/figures)
done
existing=()
for path in "${paths[@]}"; do
    if [ -e "$path" ]; then
        existing+=("$path")
    else
        echo "missing (skipped): $path"
    fi
done
# HPO: keep the studies and best parameters, not the trial checkpoints
tar czf $archive --exclude='trial_*' "${existing[@]}" hpc/logs
echo "Saved $archive ($(du -h $archive | cut -f1))"
