import argparse
import os

import seaborn as sns
from prettyPlot.plotting import plt, pretty_labels, pretty_legend

from cases.common.pipeline import run_name, step_path
from cases.common.propagation import successful_qoi
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri

# Fonts 7 pt larger than the prettyPlot defaults (labels 14, legend 13)
FONT_SIZE = 21
LEGEND_FONT_SIZE = 20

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
        "N_feat of paper_pdf_n_feat_list (no test solves, no augmentation), "
        "at the times of paper_pdf_taus"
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

    # One row per time of pdf_taus, one column per component
    components = ["x", "y", "z"]
    n_rows = len(inp.paper_pdf_taus)
    fig, axes = plt.subplots(
        n_rows, len(components), figsize=(12, 3.5 * n_rows), squeeze=False
    )
    for i_row, tau in enumerate(inp.paper_pdf_taus):
        for i_component, component in enumerate(components):
            # QoIs are ordered x, y, z at each tau of taus
            i_qoi = 3 * inp.taus.index(tau) + i_component
            ax = axes[i_row, i_component]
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
                f"${component}({tau:g})$",
                "PDF" if i_component == 0 else "",
                ax=ax,
                grid=False,
                fontname="Times",
                fontsize=FONT_SIZE,
            )
    fig.tight_layout()
    # Legend above the panels, placed after tight_layout so that
    # it does not shrink the panels; it hides no curve
    pretty_legend(
        ax=axes[0, 0],
        fontname="Times",
        fontsize=LEGEND_FONT_SIZE,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        # Narrower than the panels: the legend wraps on two rows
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
