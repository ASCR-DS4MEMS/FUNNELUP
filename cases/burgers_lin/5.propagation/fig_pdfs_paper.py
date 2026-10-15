import argparse
import os

import seaborn as sns
from prettyPlot.plotting import plt, pretty_labels, pretty_legend

from cases.common.pipeline import run_name, step_path
from cases.common.propagation import successful_qoi
from cases.common.qoi import QOI_NAMES_BURGERS
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri

# Fonts 7 pt larger than the prettyPlot defaults (labels 14, legend 13)
FONT_SIZE = 21
LEGEND_FONT_SIZE = 20

# Same style as the Lorenz 63 paper PDFs: full model in black, embedded
# models semi-transparent
# Embedded models: colour by N_feat (same in every case)
N_FEAT_COLORS = {
    1: "tab:blue",
    5: "tab:green",
    10: "tab:cyan",
    50: "tab:red",
}
LINEWIDTH_FULL = 3.0
LINEWIDTH_EMBEDDED = 2.5
ALPHA_EMBEDDED = 0.5


def main():
    parser = argparse.ArgumentParser(
        description="Paper QoI PDFs: full model and embedded models at each "
        "N_feat of paper_pdf_n_feat_list (no test solves, no augmentation)"
    )
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    propagation_path = step_path(args.recipe, inp.propagation_path)
    assert set(inp.paper_pdf_n_feat_list) <= set(
        N_FEAT_COLORS
    ), "one colour per N_feat"
    # Full and embedded models on the same xi (ensemble A)
    qoi_full = successful_qoi(propagation_path, "full_A")
    qoi_embedded = {
        n_feat: successful_qoi(
            propagation_path,
            f"embedded_{run_name(n_feat, False, False)}",
        )
        for n_feat in inp.paper_pdf_n_feat_list
    }

    qoi_labels = {
        "max_slope": r"$\max_x |du/dx|$",
        "shock_width": "Shock width",
    }
    n_qoi = len(QOI_NAMES_BURGERS)
    fig, axes = plt.subplots(1, n_qoi, figsize=(5 * n_qoi, 4))
    for i_qoi, qoi_name in enumerate(QOI_NAMES_BURGERS):
        ax = axes[i_qoi]
        # cut=0: the densities stop at the range of the samples
        sns.kdeplot(
            qoi_full[:, i_qoi],
            ax=ax,
            color="k",
            linewidth=LINEWIDTH_FULL,
            cut=0,
            label="Full model",
        )
        for n_feat, qoi in qoi_embedded.items():
            sns.kdeplot(
                qoi[:, i_qoi],
                ax=ax,
                color=N_FEAT_COLORS[n_feat],
                linewidth=LINEWIDTH_EMBEDDED,
                alpha=ALPHA_EMBEDDED,
                cut=0,
                label=rf"$N_{{\rm feat}}={n_feat}$",
            )
        ax.set_ylim(bottom=0)
        pretty_labels(
            qoi_labels[qoi_name],
            "PDF" if i_qoi == 0 else "",
            ax=ax,
            grid=False,
            fontname="Times",
            fontsize=FONT_SIZE,
        )
    fig.tight_layout()
    # Legend above the panels, placed after tight_layout so that
    # it does not shrink the panels; it hides no curve
    pretty_legend(
        ax=axes[0],
        fontname="Times",
        fontsize=LEGEND_FONT_SIZE,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        # Two panels only: the legend wraps on two rows
        ncol=3,
    )

    figures_path = step_path(args.recipe, inp.figures_path)
    os.makedirs(figures_path, exist_ok=True)
    for extension in ["pdf", "png"]:
        figure_file = os.path.join(
            figures_path, f"pdfs_vs_Nfeat_paper.{extension}"
        )
        fig.savefig(figure_file, bbox_inches="tight")
        logger.info(f"Saved {figure_file}")
    plt.close(fig)


if __name__ == "__main__":
    main()
