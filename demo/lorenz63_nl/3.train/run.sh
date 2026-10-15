set -e
for n_feat in 1 5 10 50; do
    for pair in "true false" "true true" "false false" "false true"; do
        set -- $pair
        python hpo.py recipes/recipe.yml --n_feat $n_feat --test_solves $1 --aug $2
        python train.py recipes/recipe.yml --n_feat $n_feat --test_solves $1 --aug $2
    done
done
