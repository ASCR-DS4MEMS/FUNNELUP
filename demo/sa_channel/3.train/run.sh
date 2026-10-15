set -e
# bash run.sh sweep: d = 1, 2, 3 at n_feat 50, test solves, no augmentation
# bash run.sh variations [d]: every n_feat and (test_solves, aug) pair at
# every d of latent_dim_variations of recipes/recipe.yml (or only at d=d)
stage=$1
if [ "$stage" = "sweep" ]; then
    for d in 1 2 3; do
        bash ../../common/hpo_parallel.sh recipes/recipe.yml --n_feat 50 --test_solves true --aug none --latent_dim $d
        python train.py recipes/recipe.yml --n_feat 50 --test_solves true --aug none --latent_dim $d
    done
elif [ "$stage" = "variations" ]; then
    # Every d of latent_dim_variations, or only the d given as second
    # argument (bash run.sh variations 2)
    if [ -n "$2" ]; then
        ds=$2
    else
        ds=$(python -c "import yaml; print(' '.join(str(d) for d in yaml.safe_load(open('recipes/recipe.yml'))['latent_dim_variations'] or []))")
    fi
    if [ -z "$ds" ]; then
        echo "Set latent_dim_variations in recipes/recipe.yml first"
        exit 1
    fi
    # hpo_from_sweep: no HPO, train.py uses the sweep's hyperparameters
    hpo_from_sweep=$(python -c "import yaml; print(yaml.safe_load(open('recipes/recipe.yml'))['hpo_from_sweep'])")
    # test_solves values of the variations (variations_test_solves)
    test_solves_list=$(python -c "import yaml; print(' '.join(str(t).lower() for t in yaml.safe_load(open('recipes/recipe.yml'))['variations_test_solves']))")
    for d in $ds; do
        for n_feat in 1 5 10 50; do
            for test_solves in $test_solves_list; do
                for aug in none transient; do
                    # Already trained by the sweep
                    if [ "$n_feat $test_solves $aug" = "50 true none" ]; then
                        continue
                    fi
                    if [ "$hpo_from_sweep" = "False" ]; then
                        bash ../../common/hpo_parallel.sh recipes/recipe.yml --n_feat $n_feat --test_solves $test_solves --aug $aug --latent_dim $d
                    fi
                    python train.py recipes/recipe.yml --n_feat $n_feat --test_solves $test_solves --aug $aug --latent_dim $d
                done
            done
        done
    done
else
    echo "Usage: bash run.sh sweep|variations"
    exit 1
fi
