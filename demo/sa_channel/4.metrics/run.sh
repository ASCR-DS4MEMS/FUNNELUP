set -e
# bash run.sh sweep: metrics of the d sweep (see 3.train/run.sh)
# bash run.sh variations [d]: metrics of every run at every d of
# latent_dim_variations (or only at d)
stage=$1
if [ "$stage" = "sweep" ]; then
    for d in 1 2 3; do
        python metrics.py recipes/recipe.yml --n_feat 50 --test_solves true --aug none --latent_dim $d
        # Test L and L_inf during training
        python fig_test_loss.py recipes/recipe.yml --n_feat 50 --test_solves true --aug none --latent_dim $d
    done
elif [ "$stage" = "variations" ]; then
    # Every d of latent_dim_variations, or only the d given as second
    # argument (bash run.sh variations 2)
    if [ -n "$2" ]; then
        ds=$2
    else
        ds=$(python -c "import yaml; print(' '.join(str(d) for d in yaml.safe_load(open('../3.train/recipes/recipe.yml'))['latent_dim_variations'] or []))")
    fi
    if [ -z "$ds" ]; then
        echo "Set latent_dim_variations in 3.train/recipes/recipe.yml first"
        exit 1
    fi
    # test_solves values of the variations (variations_test_solves)
    test_solves_list=$(python -c "import yaml; print(' '.join(str(t).lower() for t in yaml.safe_load(open('../3.train/recipes/recipe.yml'))['variations_test_solves']))")
    for d in $ds; do
        for n_feat in 1 5 10 50; do
            for test_solves in $test_solves_list; do
                for aug in none transient; do
                    if [ "$n_feat $test_solves $aug" = "50 true none" ]; then
                        continue
                    fi
                    python metrics.py recipes/recipe.yml --n_feat $n_feat --test_solves $test_solves --aug $aug --latent_dim $d
                done
            done
        done
    done
else
    echo "Usage: bash run.sh sweep|variations"
    exit 1
fi
python tab_val_loss.py recipes/recipe.yml
