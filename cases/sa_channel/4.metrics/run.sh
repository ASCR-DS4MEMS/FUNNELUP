set -e
# bash run.sh sweep: metrics of the d sweep (see 3.train/run.sh)
# bash run.sh variations: metrics of every run at latent_dim_variations
stage=$1
if [ "$stage" = "sweep" ]; then
    for d in 1 2 3; do
        python metrics.py recipes/recipe.yml --n_feat 50 --test_solves true --aug none --latent_dim $d
        # Test L and L_inf during training
        python fig_test_loss.py recipes/recipe.yml --n_feat 50 --test_solves true --aug none --latent_dim $d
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
                python metrics.py recipes/recipe.yml --n_feat $n_feat --test_solves $test_solves --aug $aug --latent_dim $d
            done
        done
    done
else
    echo "Usage: bash run.sh sweep|variations"
    exit 1
fi
python tab_val_loss.py recipes/recipe.yml
