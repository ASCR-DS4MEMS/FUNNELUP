# Usage: bash run.sh <d> (embedding dimension)
set -e
d=$1
for method in mse; do
    bash ../../../demo/common/hpo_parallel.sh recipes/recipe.yml --method $method --latent_dim $d
    python train.py recipes/recipe.yml --method $method --latent_dim $d
done
