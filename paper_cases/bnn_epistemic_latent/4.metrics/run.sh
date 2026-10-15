# Usage: bash run.sh <d> (embedding dimension); the table lists the runs
# found (latent_dims of the recipe, n/a for the missing ones)
set -e
d=$1
for method in mse; do
    python metrics.py recipes/recipe.yml --method $method --latent_dim $d
    python fig_method.py recipes/recipe.yml --method $method --latent_dim $d
done
python tab_metrics.py recipes/recipe.yml
