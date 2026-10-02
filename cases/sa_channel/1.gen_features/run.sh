set -e
python gen_features.py recipes/recipe.yml
python plot_solutions.py recipes/recipe.yml
