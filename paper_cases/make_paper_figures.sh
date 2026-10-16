# Every figure and table of Sec. 5 of the manuscript, from the stored results
# (paper_cases/data_resources): no solve, no training. Each script writes to
# the figures and tables folders of its step (data_resources/<case>/<step>/);
# the files of the manuscript are then copied to data_resources/paper_figures
# under their manuscript numbers. Run from anywhere:
#     bash paper_cases/make_paper_figures.sh
set -e
cd "$(dirname "$0")/.."
export MPLBACKEND=Agg
P=paper_cases
D=$P/data_resources
OUT=$D/paper_figures
mkdir -p $OUT
recipe() { echo "$P/$1/$2/recipes/recipe.yml"; }
# Run names of the paper: no test solves, no augmentation
paper_run="--test_solves false --aug false"

for c in lorenz63_lin lorenz63_nl burgers_lin burgers_nl; do
    # Figs. 2, 6: test L and L_inf during training, N_feat = 50
    python demo/$c/4.metrics/fig_test_loss.py $(recipe $c 4.metrics) --n_feat 50 $paper_run
    # Figs. 3, 7: xi and xi'', N_feat = 1
    python demo/$c/5.propagation/fig_corner.py $(recipe $c 5.propagation) --n_feat 1 $paper_run
    # Figs. 4 (top), 8: QoI PDFs vs N_feat
    python $P/$c/5.propagation/fig_pdfs_paper.py $(recipe $c 5.propagation)
done
for c in lorenz63_lin lorenz63_nl; do
    # Fig. 4 (bottom): W1 vs tau, N_feat = 1
    python demo/$c/5.propagation/fig_w1_tau.py $(recipe $c 5.propagation) --n_feat 1 $paper_run
done

# SA channel: Fig. 10 (N_feat = 50, d = 3), Fig. 11 (N_feat = 1, d = 3),
# Fig. 12 (PDFs vs d at N_feat = paper_n_feat, vs N_feat at d = 3), Table 2
sa_run="--test_solves false --aug none --latent_dim 3"
python demo/sa_channel/4.metrics/fig_test_loss.py $(recipe sa_channel 4.metrics) --n_feat 50 $sa_run
python demo/sa_channel/5.propagation/fig_corner.py $(recipe sa_channel 5.propagation) --n_feat 1 $sa_run
python $P/sa_channel/5.propagation/fig_pdfs_paper.py $(recipe sa_channel 5.propagation)
python demo/sa_channel/5.propagation/tab_propagation.py $(recipe sa_channel 5.propagation)

# BNN: Tables 3, 4, Fig. 13
for c in bnn_epistemic bnn_aleatoric; do
    python $P/$c/4.metrics/tab_metrics.py $(recipe $c 4.metrics)
    python $P/$c/4.metrics/fig_parity_paper.py $(recipe $c 4.metrics)
done
python $P/bnn_epistemic/4.metrics/fig_directions_paper.py $(recipe bnn_epistemic 4.metrics)

# Figs. 1, 5, 9: solution samples
python $P/summary/fig_solutions.py --results $D --figures_path $D/summary/figures

# Copy under the manuscript numbers
copy() { cp "$D/$1" "$OUT/$2"; }
copy summary/figures/solutions_lorenz63.pdf fig01_solutions_lorenz63.pdf
copy summary/figures/solutions_burgers.pdf fig05_solutions_burgers.pdf
copy summary/figures/solutions_sa.pdf fig09_solutions_sa.pdf
for v in lin nl; do
    copy lorenz63_$v/4.metrics/figures/test_loss_N_feat_50_test_solves_false_aug_false.pdf fig02_test_loss_lorenz63_$v.pdf
    copy lorenz63_$v/5.propagation/figures/corner_N_feat_1_test_solves_false_aug_false.pdf fig03_corner_lorenz63_$v.pdf
    copy lorenz63_$v/5.propagation/figures/pdfs_vs_Nfeat_paper.pdf fig04_pdfs_lorenz63_$v.pdf
    copy lorenz63_$v/5.propagation/figures/w1_tau_N_feat_1_test_solves_false_aug_false.pdf fig04_w1_tau_lorenz63_$v.pdf
    copy burgers_$v/4.metrics/figures/test_loss_N_feat_50_test_solves_false_aug_false.pdf fig06_test_loss_burgers_$v.pdf
    copy burgers_$v/5.propagation/figures/corner_N_feat_1_test_solves_false_aug_false.pdf fig07_corner_burgers_$v.pdf
    copy burgers_$v/5.propagation/figures/pdfs_vs_Nfeat_paper.pdf fig08_pdfs_burgers_$v.pdf
done
copy sa_channel/4.metrics/figures/test_loss_N_feat_50_test_solves_false_aug_none_d_3.pdf fig10_test_loss_sa.pdf
copy sa_channel/5.propagation/figures/corner_N_feat_1_test_solves_false_aug_none_d_3.pdf fig11_corner_sa.pdf
copy sa_channel/5.propagation/figures/pdfs_vs_d_paper.pdf fig12_pdfs_vs_d_sa.pdf
copy sa_channel/5.propagation/figures/pdfs_vs_Nfeat_paper.pdf fig12_pdfs_vs_Nfeat_sa.pdf
copy bnn_epistemic/4.metrics/figures/parity_std_paper.pdf fig13_parity_std_bnn_epistemic.pdf
copy bnn_epistemic/4.metrics/figures/directions_paper.pdf fig13_directions_bnn_epistemic.pdf
copy sa_channel/5.propagation/propagation_metrics/propagation_vs_d_paper.tex tab02_sa_vs_d.tex
copy bnn_epistemic/4.metrics/metrics/metrics.tex tab03_bnn_epistemic.tex
copy bnn_aleatoric/4.metrics/metrics/metrics.tex tab04_bnn_aleatoric.tex
echo "Manuscript figures and tables in $OUT"
