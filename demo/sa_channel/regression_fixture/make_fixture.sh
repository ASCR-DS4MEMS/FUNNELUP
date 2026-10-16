# Regenerate features.npz, the full-model solves of the SA case in the
# regression test (demo/run_reg.sh): one train and one validation solve with
# the real solver, cut to 2 short pseudo-time steps (unconverged; the test
# checks the machinery, not the accuracy). The test then runs steps 2-4 on
# it without solving (an SA solve takes about a minute on a CI runner).
# Usage, from anywhere: bash demo/sa_channel/regression_fixture/make_fixture.sh
set -e
cd "$(dirname "$0")/.."
TMP=$(mktemp -d)
OUT=$TMP/run
python ../common/run_recipes.py . $OUT --set max_n_train_solves=1 \
    max_n_test_solves=0 "n_feat_list=[1]" n_val_solves=1 steps=2 dt=0.01 \
    residual_tolerance=1.0e+6
(cd 1.gen_features && python gen_features.py $OUT/1.gen_features/recipes/recipe.yml)
cp $OUT/1.gen_features/data_features/features.npz regression_fixture/features.npz
rm -rf $TMP
echo "Wrote demo/sa_channel/regression_fixture/features.npz"
