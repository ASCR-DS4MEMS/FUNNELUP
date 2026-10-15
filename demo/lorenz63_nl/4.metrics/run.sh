set -e
for n_feat in 1 5 10 50; do
    for pair in "true false" "true true" "false false" "false true"; do
        set -- $pair
        python metrics.py recipes/recipe.yml --n_feat $n_feat --test_solves $1 --aug $2
    done
done
python tab_val_loss.py recipes/recipe.yml
# Test L and L_inf during training: 50 train and 50 separate test solves,
# no augmentation
python fig_test_loss.py recipes/recipe.yml --n_feat 50 --test_solves true --aug false
