set -e
# bash run.sh sweep: d = 1, 2, 3 at n_feat 50, test solves, no augmentation
# bash run.sh variations: every n_feat and (test_solves, aug) pair at the d
# set in latent_dim_variations of recipes/recipe.yml
stage=$1
if [ "$stage" = "sweep" ]; then
    for d in 1 2 3; do
        bash ../../common/hpo_parallel.sh recipes/recipe.yml --n_feat 50 --test_solves true --aug none --latent_dim $d
        python train.py recipes/recipe.yml --n_feat 50 --test_solves true --aug none --latent_dim $d
    done
elif [ "$stage" = "variations" ]; then
    d=$(python -c "import yaml; print(yaml.safe_load(open('recipes/recipe.yml'))['latent_dim_variations'])")
    if [ "$d" = "None" ]; then
        echo "Set latent_dim_variations in recipes/recipe.yml first"
        exit 1
    fi
    for n_feat in 1 5 10 50; do
        for test_solves in true false; do
            for aug in none transient; do
                # Already trained by the sweep
                if [ "$n_feat $test_solves $aug" = "50 true none" ]; then
                    continue
                fi
                bash ../../common/hpo_parallel.sh recipes/recipe.yml --n_feat $n_feat --test_solves $test_solves --aug $aug --latent_dim $d
                python train.py recipes/recipe.yml --n_feat $n_feat --test_solves $test_solves --aug $aug --latent_dim $d
            done
        done
    done
else
    echo "Usage: bash run.sh sweep|variations"
    exit 1
fi
