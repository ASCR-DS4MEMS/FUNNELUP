set -e
# Parallel solves: one Slurm job step with all the cores (see the file)
source ../../common/solve_launcher.sh
$SOLVE_LAUNCHER python gen_features.py recipes/recipe.yml
python plot_solutions.py recipes/recipe.yml
