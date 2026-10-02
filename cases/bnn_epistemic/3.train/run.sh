set -e
for method in mse; do
    python hpo.py recipes/recipe.yml --method $method
    python train.py recipes/recipe.yml --method $method
done
