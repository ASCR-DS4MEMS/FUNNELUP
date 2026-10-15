import argparse
import os

import numpy as np
from prettyPlot.plotting import plt, pretty_labels

from cases.common.pipeline import step_path
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri

# Number of solutions plotted (the first ones of features.npz)
N_SOLUTIONS = 20


def main():
    parser = argparse.ArgumentParser(description="Plot full-model solutions")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    data_path = step_path(args.recipe, inp.data_path)
    features = np.load(os.path.join(data_path, "features.npz"))
    times = features["times"]
    states = features["states"]
    n_solutions = min(N_SOLUTIONS, states.shape[0])

    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for i_component, component in enumerate(["x", "y", "z"]):
        ax = axes[i_component]
        for i_solution in range(n_solutions):
            ax.plot(times, states[i_solution, :, i_component], linewidth=0.8)
        pretty_labels("", component, ax=ax, grid=False, fontname="Times")
    pretty_labels("t", "z", ax=axes[2], grid=False, fontname="Times")

    figure_file = os.path.join(data_path, "solutions.png")
    fig.savefig(figure_file, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {figure_file} ({n_solutions} solutions)")


if __name__ == "__main__":
    main()
