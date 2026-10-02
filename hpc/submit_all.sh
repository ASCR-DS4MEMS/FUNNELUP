# Submit every job of the campaign except the SA variations, with their
# dependencies. Run from the repository root: bash hpc/submit_all.sh
set -e
mkdir -p hpc/logs
submit() { sbatch --parsable "$@"; }

# Lorenz-63 and Burgers: steps 1-2 (all four cases), then the two training
# halves of each case, then its metrics and propagation
prepare=$(submit hpc/script_prepare_lorenz63_burgers.sh)
echo "prepare: $prepare"
for case in lorenz63_lin lorenz63_nl burgers_lin burgers_nl; do
    train_true=$(submit --dependency=afterok:$prepare hpc/script_train_${case}_test_solves_true.sh)
    train_false=$(submit --dependency=afterok:$prepare hpc/script_train_${case}_test_solves_false.sh)
    evaluate=$(submit --dependency=afterok:$train_true:$train_false hpc/script_evaluate_${case}.sh)
    echo "$case: train $train_true $train_false, evaluate $evaluate"
done

# SA (sweep stage only: the variations need latent_dim_variations, set after
# reading the sweep tables) and the two BNN cases, independent
echo "sa_sweep: $(submit hpc/script_sa_sweep.sh)"
echo "bnn_epistemic: $(submit hpc/script_bnn_epistemic.sh)"
echo "bnn_aleatoric: $(submit hpc/script_bnn_aleatoric.sh)"
