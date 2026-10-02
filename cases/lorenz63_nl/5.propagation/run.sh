set -e
python propagate_reference.py recipes/recipe.yml
for n_feat in 1 5 10 50; do
    for pair in "true false" "true true" "false false" "false true"; do
        set -- $pair
        python propagate_embedded.py recipes/recipe.yml --n_feat $n_feat --test_solves $1 --aug $2
        python metrics_propagation.py recipes/recipe.yml --n_feat $n_feat --test_solves $1 --aug $2
        python fig_pdfs.py recipes/recipe.yml --n_feat $n_feat --test_solves $1 --aug $2
        python fig_corner.py recipes/recipe.yml --n_feat $n_feat --test_solves $1 --aug $2
        python fig_w1_tau.py recipes/recipe.yml --n_feat $n_feat --test_solves $1 --aug $2
    done
done
python tab_propagation.py recipes/recipe.yml
