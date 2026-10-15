set -e
for method in mse; do
    bash ../../../demo/common/hpo_parallel.sh recipes/recipe.yml --method $method
    python train.py recipes/recipe.yml --method $method
done
