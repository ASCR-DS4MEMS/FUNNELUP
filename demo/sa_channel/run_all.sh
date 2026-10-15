set -e
# bash run_all.sh sweep: full-model solves, splits, then training, metrics
# and propagation of the d sweep. Then
# bash run_all.sh variations: training, metrics and propagation of every
# run at every d of latent_dim_variations (3.train/recipes/recipe.yml)
stage=$1
if [ "$stage" = "sweep" ]; then
    for step in 1.gen_features 2.data_split; do
        cd $step
        bash run.sh
        cd ..
    done
elif [ "$stage" != "variations" ]; then
    echo "Usage: bash run_all.sh sweep|variations"
    exit 1
fi
for step in 3.train 4.metrics 5.propagation; do
    cd $step
    bash run.sh $stage
    cd ..
done
