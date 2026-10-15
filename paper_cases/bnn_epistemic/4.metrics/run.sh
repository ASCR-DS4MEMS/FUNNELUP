set -e
for method in nsr snr as_mean as_mse mse; do
    python metrics.py recipes/recipe.yml --method $method
    python fig_method.py recipes/recipe.yml --method $method
done
python fig_active_subspace.py recipes/recipe.yml
python tab_metrics.py recipes/recipe.yml
python fig_parity_paper.py recipes/recipe.yml
python fig_directions_paper.py recipes/recipe.yml
