set -e
# Parallel solves: one Slurm job step with all the cores (see the file)
source ../../common/solve_launcher.sh
# bash run.sh sweep: full-model ensembles, then the embedded runs of the d
# sweep (see 3.train/run.sh)
# bash run.sh variations: embedded runs of every run at latent_dim_variations
stage=$1
run_one() {
    $SOLVE_LAUNCHER python propagate_embedded.py recipes/recipe.yml "$@"
    python metrics_propagation.py recipes/recipe.yml "$@"
    python fig_pdfs.py recipes/recipe.yml "$@"
    python fig_corner.py recipes/recipe.yml "$@"
}
if [ "$stage" = "sweep" ]; then
    $SOLVE_LAUNCHER python propagate_reference.py recipes/recipe.yml
    for d in 1 2 3; do
        run_one --n_feat 50 --test_solves true --aug none --latent_dim $d
    done
elif [ "$stage" = "variations" ]; then
    d=$(python -c "import yaml; print(yaml.safe_load(open('../3.train/recipes/recipe.yml'))['latent_dim_variations'])")
    if [ "$d" = "None" ]; then
        echo "Set latent_dim_variations in 3.train/recipes/recipe.yml first"
        exit 1
    fi
    for n_feat in 1 5 10 50; do
        for test_solves in true false; do
            for aug in none transient; do
                if [ "$n_feat $test_solves $aug" = "50 true none" ]; then
                    continue
                fi
                run_one --n_feat $n_feat --test_solves $test_solves --aug $aug --latent_dim $d
            done
        done
    done
else
    echo "Usage: bash run.sh sweep|variations"
    exit 1
fi
python tab_propagation.py recipes/recipe.yml
