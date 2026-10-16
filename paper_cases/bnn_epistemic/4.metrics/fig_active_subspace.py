import argparse
import os

import numpy as np

from demo.common.pipeline import step_path
from funnelup.basicutilityc import ReadInput as ri
from paper_cases.bnn_common.embeddings import AS_SCALARIZATIONS
from paper_cases.bnn_common.figures import plot_active_subspaces
from paper_cases.bnn_common.parameters import epistemic_parameter_labels


def main():
    parser = argparse.ArgumentParser(description="Active-subspace figures")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    analytical_recipe = step_path(args.recipe, inp.analytical_recipe)
    embeddings_path = step_path(
        analytical_recipe, ri.basic_input(analytical_recipe).embeddings_path
    )
    eigenvalues = {}
    directions = {}
    for scalarization in AS_SCALARIZATIONS:
        embedding = np.load(
            os.path.join(embeddings_path, f"as_{scalarization}.npz")
        )
        eigenvalues[scalarization] = embedding["eigenvalues"]
        directions[scalarization] = embedding["W"]
    plot_active_subspaces(
        eigenvalues,
        directions,
        epistemic_parameter_labels(),
        step_path(args.recipe, inp.figures_path),
        "active_subspace",
    )


if __name__ == "__main__":
    main()
