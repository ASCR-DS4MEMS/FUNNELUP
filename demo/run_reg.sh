# Regression test of the demo (CI): every case runs through every step with
# tiny settings (one full-model solve, a 2-trial HPO starting from the HPC
# hyperparameters, 20 Adamax and 2 LBFGS steps, small validation and
# propagation ensembles), then demo/common/check_run.py checks the outputs
# (files, HPO trials, finite L, L_inf and W1). It checks that the machinery
# runs, not the accuracy. The SA solves are cut to 2 short pseudo-time
# steps (unconverged, residual check off): about 20 s each.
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
# SA: 6 propagation samples (the corner plot needs more samples than the 5
# dimensions of xi), 4 solves at a time
N_WORKERS=${N_WORKERS:-4} run_case sa_channel \
    N_feat_1_test_solves_false_aug_none_d_3 \
    "n_val_solves=1 n_propagation_samples=6 steps=2 dt=0.01 residual_tolerance=1.0e+6"
rm -rf $OUT
echo "Regression test passed"
