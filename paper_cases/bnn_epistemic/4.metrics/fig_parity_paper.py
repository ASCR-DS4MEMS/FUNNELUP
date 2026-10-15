import argparse
import json
import os

import numpy as np

from paper_cases.bnn_common.figures import METHOD_LABELS, plot_parity_methods
from demo.common.pipeline import step_path
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def main():
    parser = argparse.ArgumentParser(
        description="Parity of the mean and std of chi: NUE and the best "
        "baseline"
    )
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    metrics_path = step_path(args.recipe, inp.metrics_path)

    # Best baseline: the lowest W1 of the predictive distribution of chi
    # (embedded vs ensemble B) among parity_baselines
    w1 = {}
    for method in inp.parity_baselines:
        with open(os.path.join(metrics_path, f"{method}.json")) as f:
            w1[method] = json.load(f)["errors"]["embedded"]["w1"]
    best = min(w1, key=w1.get)
    logger.info(f"W1 of the baselines: {w1}; best: {best}")

    moments = {
        method: np.load(os.path.join(metrics_path, f"{method}_moments.npz"))
        for method in ["mse", best]
    }
    figures_path = step_path(args.recipe, inp.figures_path)
    for moment in ["mean", "std"]:
        # The original moments (ensemble B) are the same for every method
        original = moments["mse"][f"{moment}_original"]
        assert np.array_equal(original, moments[best][f"{moment}_original"])
        plot_parity_methods(
            original,
            {
                METHOD_LABELS[method]: moments[method][f"{moment}_embedded"]
                for method in ["mse", best]
            },
            moment,
            figures_path,
            f"parity_{moment}_paper",
        )


if __name__ == "__main__":
    main()
