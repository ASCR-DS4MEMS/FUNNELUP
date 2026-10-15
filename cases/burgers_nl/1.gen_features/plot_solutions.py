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
    x = features["x"]
    u = features["u"]
    stochastic_parameters = features["stochastic_parameters"]
    n_solutions = min(N_SOLUTIONS, u.shape[0])

    fig, ax = plt.subplots(figsize=(6, 4))
    for i_solution in range(n_solutions):
        w1 = stochastic_parameters[i_solution, 0]
        w2 = stochastic_parameters[i_solution, 1]
        ax.plot(
            x,
            u[i_solution],
            linewidth=1,
            label=rf"$\xi_1$={w1:.2f}, $\xi_2$={w2:.2f}",
        )
    pretty_labels("x", "u", ax=ax, grid=False, fontname="Times")
    # ax.legend(fontsize=7)

    figure_file = os.path.join(data_path, "solutions.png")
    fig.savefig(figure_file, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {figure_file} ({n_solutions} solutions)")


if __name__ == "__main__":
    main()
