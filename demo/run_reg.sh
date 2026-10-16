# Regression test of the demo (CI): every case runs through every step with
# tiny settings (one full-model solve, a 2-trial HPO starting from the HPC
# hyperparameters, 20 Adamax and 2 LBFGS steps, small validation and
# propagation ensembles), then demo/common/check_run.py checks the outputs
# (files, HPO trials, finite L, L_inf and W1). It checks that the machinery
# runs, not the accuracy. The SA case runs steps 2-4 on committed solves
# (no full-model solve in the test).
# Usage, from anywhere: bash demo/run_reg.sh
set -e
cd "$(dirname "$0")"
export MPLBACKEND=Agg
OUT=$(mktemp -d)
N_TRIALS=2
TINY="num_steps_adam=20 num_steps_lbfgs=2 lbfgs_num_data=100 n_xi_lbfgs=16"
TINY="$TINY n_xi_test=32 n_xi_val=20"
run_case() {
    case=$1; run=$2; set_values=$3
    start=$(date +%s)
    if ! N_FEAT=1 N_TRIALS=$N_TRIALS OUT=$OUT/$case SET="$TINY $set_values" \
        bash $case/run_all.sh > $OUT/$case.log 2>&1; then
        tail -n 30 $OUT/$case.log
        echo "Regression test: $case failed (log: $OUT/$case.log)"
        exit 1
    fi
    (cd common && python check_run.py $OUT/$case $run $N_TRIALS)
    echo "    $case: $(($(date +%s) - start)) s"
}
for case in lorenz63_lin lorenz63_nl burgers_lin burgers_nl; do
    run_case $case N_feat_1_test_solves_false_aug_false \
        "n_val_solves=5 n_propagation_samples=10"
done
# SA: steps 2-4 on the committed solves of sa_channel/regression_fixture (an
# SA solve takes about a minute on a CI runner; make_fixture.sh regenerates
# them); no propagation (step 5 solves)
start=$(date +%s)
sa_run=N_feat_1_test_solves_false_aug_none_d_3
sa_args="--n_feat 1 --test_solves false --aug none --latent_dim 3"
sa_out=$OUT/sa_channel
recipe() { echo "$sa_out/$1/recipes/recipe.yml"; }
if ! (python common/run_recipes.py sa_channel $sa_out --run $sa_run --set \
        $TINY max_n_train_solves=1 max_n_test_solves=0 "n_feat_list=[1]" \
        n_val_solves=1 n_trials=$N_TRIALS \
    && mkdir -p $sa_out/1.gen_features/data_features \
    && cp sa_channel/regression_fixture/features.npz \
        $sa_out/1.gen_features/data_features/ \
    && cd sa_channel \
    && (cd 2.data_split && python data_split.py $(recipe 2.data_split)) \
    && (cd 3.train && python hpo.py $(recipe 3.train) $sa_args \
        && python train.py $(recipe 3.train) $sa_args) \
    && (cd 4.metrics && python metrics.py $(recipe 4.metrics) $sa_args \
        && python fig_test_loss.py $(recipe 4.metrics) $sa_args)) \
    > $OUT/sa_channel.log 2>&1; then
    tail -n 30 $OUT/sa_channel.log
    echo "Regression test: sa_channel failed (log: $OUT/sa_channel.log)"
    exit 1
fi
(cd common && python check_run.py $sa_out $sa_run $N_TRIALS --no_propagation)
echo "    sa_channel: $(($(date +%s) - start)) s"
rm -rf $OUT
echo "Regression test passed"
