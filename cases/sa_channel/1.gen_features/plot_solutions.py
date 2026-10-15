import argparse
import os

import numpy as np
from prettyPlot.plotting import plt, pretty_labels

from cases.common.pipeline import step_path
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri

# Number of solutions plotted (the first ones of features.npz)
N_SOLUTIONS = 100


def main():
    parser = argparse.ArgumentParser(description="Plot full-model solutions")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    data_path = step_path(args.recipe, inp.data_path)
    features = np.load(os.path.join(data_path, "features.npz"))
    # Wall point excluded (y+ = 0) for the log axis
    y_plus = features["y_plus"][1:]
    fields = {
        r"$U^+$": features["U_plus"][:, 1:],
        r"$\nu_t^*$": features["nuT_star"][:, 1:],
    }
    n_solutions = min(N_SOLUTIONS, features["U_plus"].shape[0])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, field_name in zip(axes, fields):
        for i_solution in range(n_solutions):
            ax.plot(
                y_plus, fields[field_name][i_solution], linewidth=1, color="k"
            )
        ax.set_xscale("log")
        pretty_labels(
            r"$y^+$", field_name, ax=ax, grid=False, fontname="Times"
        )

    figure_file = os.path.join(data_path, "solutions.png")
    fig.savefig(figure_file, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {figure_file} ({n_solutions} solutions)")


if __name__ == "__main__":
    main()
