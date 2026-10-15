# Solutions of the Lorenz 63 and Burgers cases (fig_solutions.py): 50
# solutions per closure, linear in blue and nonlinear in red. Run from this
# folder.
#
# bash run.sh [results]: figures from the full-model ensembles of the stored
#     results (../data_resources), written to
#     ../data_resources/summary/figures.
# bash run.sh scratch: first recomputes the full-model ensembles of the four
#     cases (propagate_reference.py of each 5.propagation step: recipes only,
#     no training, a few seconds per case), then writes the figures to
#     figures/.
set -e
mode=${1:-results}
case "$mode" in
    results)
        results=../data_resources
        figures_path=$results/summary/figures
        ;;
    scratch)
        results=../../demo
        figures_path=figures
        for c in lorenz63_lin lorenz63_nl burgers_lin burgers_nl; do
            (cd ../../demo/$c/5.propagation && python propagate_reference.py recipes/recipe.yml)
        done
        ;;
    *)
        echo "Usage: bash run.sh [results|scratch]"
        exit 1
        ;;
esac
for c in lorenz63_lin lorenz63_nl burgers_lin burgers_nl; do
    test -f $results/$c/5.propagation/propagation/full_A.npz || {
        echo "Missing $results/$c/5.propagation/propagation/full_A.npz: run bash run.sh scratch, or propagate_reference.py of $c"
        exit 1
    }
done
python fig_solutions.py --results $results --figures_path $figures_path
