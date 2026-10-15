import os

import numpy as np
import seaborn as sns
from matplotlib.ticker import MaxNLocator
from prettyPlot.plotting import plt, pretty_labels, pretty_legend

from cases.common.pipeline import run_arguments, run_name, step_path
from cases.common.qoi import qoi_names_sa
from cases.common.sa_channel import AUG_MODES
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def successful_qoi(propagation_path: str, ensemble_name: str) -> np.ndarray:
    """QoIs of the successful solves of an ensemble, shape (n, n_qoi)."""
    ensemble = np.load(os.path.join(propagation_path, f"{ensemble_name}.npz"))
    qoi = ensemble["qoi"][ensemble["success"]]
    return qoi


def main():
    args = run_arguments(
        "QoI PDFs, full vs embedded model, of one run",
        aug_modes=AUG_MODES,
        latent_dim=True,
    )
    inp = ri.basic_input(args.recipe)
    name = run_name(args.n_feat, args.test_solves, args.aug, args.latent_dim)
    propagation_path = step_path(args.recipe, inp.propagation_path)
    # Full and embedded models on the same xi (ensemble A)
    qoi_full = successful_qoi(propagation_path, "full_A")
    qoi_embedded = successful_qoi(propagation_path, f"embedded_{name}")

    qoi_labels = []
    for field in ["U^+", r"\nu_t^*"]:
        for y_plus in inp.y_plus_targets:
            qoi_labels.append(f"${field}$ at $y^+={y_plus:g}$")
    qoi_names = qoi_names_sa(inp.y_plus_targets)
    n_targets = len(inp.y_plus_targets)
    fig, axes = plt.subplots(
        2, n_targets, figsize=(5 * n_targets, 8), squeeze=False
    )
    axes = axes.flatten()
    for i_qoi in range(len(qoi_names)):
        ax = axes[i_qoi]
        # cut=0: the densities stop at the range of the samples (the QoIs
        # are positive)
        sns.kdeplot(
            qoi_full[:, i_qoi], ax=ax, color="k", cut=0, label="Full model"
        )
        sns.kdeplot(
            qoi_embedded[:, i_qoi],
            ax=ax,
            color="b",
            linestyle="--",
            cut=0,
            label="Embedded",
        )
        ax.set_ylim(bottom=0)
        # The posterior spread of the QoIs is small: few ticks, no overlap
        ax.xaxis.set_major_locator(MaxNLocator(4))
        pretty_labels(
            qoi_labels[i_qoi], "PDF", ax=ax, grid=False, fontname="Times"
        )
    pretty_legend(ax=axes[0], fontname="Times")

    figures_path = step_path(args.recipe, inp.figures_path)
    os.makedirs(figures_path, exist_ok=True)
    for extension in ["pdf", "png"]:
        figure_file = os.path.join(figures_path, f"pdfs_{name}.{extension}")
        fig.savefig(figure_file, bbox_inches="tight")
        logger.info(f"Saved {figure_file}")
    plt.close(fig)


if __name__ == "__main__":
    main()
