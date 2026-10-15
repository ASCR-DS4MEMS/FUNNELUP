import argparse
import os

import numpy as np
import seaborn as sns
from matplotlib.ticker import MaxNLocator
from prettyPlot.plotting import plt, pretty_labels, pretty_legend

from cases.common.pipeline import recipe_chain, run_name, step_path
from cases.common.propagation import successful_qoi
from cases.common.qoi import qoi_names_sa
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri

# Fonts 7 pt larger than the prettyPlot defaults (labels 14, legend 13)
FONT_SIZE = 21
LEGEND_FONT_SIZE = 20

# Embedded models: d = 1, 2, 3 in blue, grey, red; N_feat by
# N_FEAT_COLORS (same as Lorenz 63 and Burgers); all lines solid, 1 pt wider
# than the default (1.5)
D_COLORS = ["tab:blue", "tab:gray", "tab:red"]
# Embedded models: colour by N_feat (same in every case)
N_FEAT_COLORS = {
    1: "tab:blue",
    5: "tab:green",
    10: "tab:cyan",
    50: "tab:red",
}
LINEWIDTH_FULL = 3.0
LINEWIDTH_EMBEDDED = 2.5


def plot_pdfs(
    qoi_full,
    qoi_embedded: dict,
    colors: list[str],
    qoi_labels,
    figures_path: str,
    stem: str,
    font_size: float = FONT_SIZE,
    legend_font_size: float = LEGEND_FONT_SIZE,
    n_columns: int | None = None,
    panel_size: tuple[float, float] = (4.5, 4.0),
    legend_columns: int | None = None,
    max_x_ticks: int = 3,
    max_y_ticks: int | None = None,
):
    """QoI PDFs of the full model and of several embedded models, one panel
    per QoI, side by side or on a grid.

    Parameters
    ----------
    qoi_full : np.ndarray
        QoIs of the full model, shape (n, n_qoi).
    qoi_embedded : dict
        Legend label -> QoIs of an embedded model, shape (n, n_qoi), in the
        order of the legend.
    colors : list[str]
        Colour of each embedded model, in the same order.
    qoi_labels : list[str]
        Axis label of each QoI.
    figures_path, stem : str
        Folder and name of the figure files.
    font_size, legend_font_size : float
        Font sizes of the labels and tick labels, and of the legend.
    n_columns : int or None
        Panels per row; None: all panels in one row.
    panel_size : tuple[float, float]
        Width and height of each panel (inches).
    legend_columns : int or None
        Columns of the legend; None: all entries in one row.
    max_x_ticks : int
        Maximum number of x ticks.
    max_y_ticks : int or None
        Maximum number of y ticks; None: matplotlib default.
    """
    n_qoi = qoi_full.shape[1]
    assert len(qoi_embedded) == len(colors), "one colour per embedded model"
    if n_columns is None:
        n_columns = n_qoi
    if legend_columns is None:
        legend_columns = 1 + len(qoi_embedded)
    n_rows = int(np.ceil(n_qoi / n_columns))
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(panel_size[0] * n_columns, panel_size[1] * n_rows),
    )
    axes = np.atleast_1d(axes).flatten()
    for i_qoi, ax in enumerate(axes):
        # cut=0: the densities stop at the range of the samples
        sns.kdeplot(
            qoi_full[:, i_qoi],
            ax=ax,
            color="k",
            linewidth=LINEWIDTH_FULL,
            cut=0,
            label="Full model",
        )
        for color, (label, qoi) in zip(colors, qoi_embedded.items()):
            sns.kdeplot(
                qoi[:, i_qoi],
                ax=ax,
                color=color,
                linewidth=LINEWIDTH_EMBEDDED,
                cut=0,
                label=label,
            )
        ax.set_ylim(bottom=0)
        # The posterior spread of the QoIs is small and the labels large:
        # few ticks, no overlap
        ax.xaxis.set_major_locator(MaxNLocator(max_x_ticks))
        if max_y_ticks is not None:
            ax.yaxis.set_major_locator(MaxNLocator(max_y_ticks))
        # y label on the first panel of each row
        if i_qoi % n_columns == 0:
            ylabel = "PDF"
        else:
            ylabel = ""
        pretty_labels(
            qoi_labels[i_qoi],
            ylabel,
            ax=ax,
            grid=False,
            fontname="Times",
            fontsize=font_size,
        )
    fig.tight_layout()
    # Legend above the panels, placed after tight_layout so that
    # it does not shrink the panels; it hides no curve
    pretty_legend(
        ax=axes[0],
        fontname="Times",
        fontsize=legend_font_size,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=legend_columns,
    )
    os.makedirs(figures_path, exist_ok=True)
    for extension in ["pdf", "png"]:
        figure_file = os.path.join(figures_path, f"{stem}.{extension}")
        fig.savefig(figure_file, bbox_inches="tight")
        logger.info(f"Saved {figure_file}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Paper QoI PDFs: full model vs embedded models at each d "
        "(N_feat = paper_n_feat), and at each N_feat of paper_pdf_n_feat_list "
        "(d = paper_latent_dim); "
        "no test solves, no augmentation"
    )
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    recipes = recipe_chain(step_path(args.recipe, inp.train_recipe))
    propagation_path = step_path(args.recipe, inp.propagation_path)
    figures_path = step_path(args.recipe, inp.figures_path)

    # Full and embedded models on the same xi (ensemble A)
    qoi_full = successful_qoi(propagation_path, "full_A")
    qoi_labels = []
    for field in ["U^+", r"\nu_t^*"]:
        for y_plus in inp.y_plus_targets:
            qoi_labels.append(f"${field}$ at $y^+={y_plus:g}$")
    assert len(qoi_labels) == len(qoi_names_sa(inp.y_plus_targets))

    def embedded(n_feat, latent_dim):
        name = run_name(n_feat, False, "none", latent_dim)
        return successful_qoi(propagation_path, f"embedded_{name}")

    plot_pdfs(
        qoi_full,
        {
            f"$d={d}$": embedded(inp.paper_n_feat, d)
            for d in recipes["inp_train"].latent_dim_variations
        },
        D_COLORS,
        qoi_labels,
        figures_path,
        "pdfs_vs_d_paper",
    )
    qoi_embedded_vs_n_feat = {
        rf"$N_{{\rm feat}}={n}$": embedded(n, inp.paper_latent_dim)
        for n in inp.paper_pdf_n_feat_list
    }
    n_feat_colors = [N_FEAT_COLORS[n] for n in inp.paper_pdf_n_feat_list]
    plot_pdfs(
        qoi_full,
        qoi_embedded_vs_n_feat,
        n_feat_colors,
        qoi_labels,
        figures_path,
        "pdfs_vs_Nfeat_paper",
    )
    # Presentation: fonts 2.5 times larger, so panels on a 2 x 2 grid, larger
    # panels, fewer ticks and the legend on 2 rows
    plot_pdfs(
        qoi_full,
        qoi_embedded_vs_n_feat,
        n_feat_colors,
        qoi_labels,
        figures_path,
        "pdfs_vs_Nfeat_presentation",
        font_size=2.5 * FONT_SIZE,
        legend_font_size=2.5 * LEGEND_FONT_SIZE,
        n_columns=2,
        panel_size=(9.0, 5.5),
        legend_columns=3,
        max_x_ticks=2,
        max_y_ticks=3,
    )


if __name__ == "__main__":
    main()
