# Demo of the turbulent channel flow, Spalart-Allmaras case: full-model solves, data split, training
# of the embedding, validation metrics and uncertainty propagation, for
# one run. Settings (environment variables):
#   N_FEAT   full-model solves whose local features train the embedding
#            (default 50); the test loss uses the same features, the
#            validation uses separate solves
#   N_TRIALS hyperparameter search trials (default 0: train with the best
#            hyperparameters found on HPC for the closest N_feat,
#            3.train/hpc_best_params; >= 1: a search starting from them)
#   D        dimension of the embedding (default 3)
#   N_WORKERS full-model solves at a time (default 1; ~45 s per solve)
#   OUT      output folder (default outputs); CLEAN=1 replaces an existing one
#   SET      more recipe values, e.g. SET="num_steps_adam=500"
# Usage, from anywhere: bash run_all.sh, or e.g. N_FEAT=5 N_TRIALS=10 bash run_all.sh
set -e
cd "$(dirname "$0")"
N_FEAT=${N_FEAT:-50}
N_TRIALS=${N_TRIALS:-0}
OUT=${OUT:-outputs}
D=${D:-3}
run="--n_feat $N_FEAT --test_solves false --aug none --latent_dim $D"
name=N_feat_${N_FEAT}_test_solves_false_aug_none_d_${D}
clean=""
if [ "${CLEAN:-0}" = 1 ]; then clean=--clean; fi
python ../common/run_recipes.py . $OUT $clean --run $name --set \
    max_n_train_solves=$N_FEAT max_n_test_solves=0 "n_feat_list=[$N_FEAT]" \
    n_trials=$N_TRIALS $SET
OUT=$(cd $OUT && pwd)
recipe() { echo "$OUT/$1/recipes/recipe.yml"; }

# 1. Full-model solves (train and validation) and their local features
(cd 1.gen_features && python gen_features.py $(recipe 1.gen_features) && python plot_solutions.py $(recipe 1.gen_features))
# 2. Splits
(cd 2.data_split && python data_split.py $(recipe 2.data_split))
# 3. Embedding: optional hyperparameter search, then training
if [ $N_TRIALS -gt 0 ]; then
    (cd 3.train && python hpo.py $(recipe 3.train) $run)
fi
(cd 3.train && python train.py $(recipe 3.train) $run)
# 4. Validation L and L_inf, test losses during training
(cd 4.metrics && python metrics.py $(recipe 4.metrics) $run && python fig_test_loss.py $(recipe 4.metrics) $run)
# 5. Propagation: full model on ensembles A and B and at the mean xi, embedded
# model on xi''(A), W1 per QoI, figures
(cd 5.propagation && python propagate_reference.py $(recipe 5.propagation) \
    && python propagate_embedded.py $(recipe 5.propagation) $run \
    && python metrics_propagation.py $(recipe 5.propagation) $run \
    && python fig_pdfs.py $(recipe 5.propagation) $run \
    && python fig_corner.py $(recipe 5.propagation) $run)
python ../common/summarize_run.py $OUT $name
