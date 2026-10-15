import argparse
import os

import numpy as np

from paper_cases.bnn_common.embeddings import principal_direction
from paper_cases.bnn_common.figures import METHOD_LABELS, plot_directions
from paper_cases.bnn_common.parameters import epistemic_parameter_labels
from demo.common.pipeline import step_path
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def main():
    parser = argparse.ArgumentParser(
        description="Active direction of AS-MSE and principal direction "
        "of NUE, in the raw weights"
    )
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    analytical_recipe = step_path(args.recipe, inp.analytical_recipe)
    embeddings_path = step_path(
        analytical_recipe, ri.basic_input(analytical_recipe).embeddings_path
    )
    metrics_path = step_path(args.recipe, inp.metrics_path)

    # AS-MSE: first active direction (unit norm)
    as_direction = np.load(os.path.join(embeddings_path, "as_mse.npz"))["W"]
    as_direction = as_direction[:, 0]
    # NUE: the d = 1 decoder output is a curve in weight space; its first
    # principal direction over the reconstructed ensemble xi''(A), with the
    # sign that makes it point along the AS direction
    reconstructed = np.load(os.path.join(metrics_path, "mse_moments.npz"))[
        "reconstructed_A"
    ]
    nue_direction, fraction = principal_direction(reconstructed)
    if nue_direction @ as_direction < 0:
        nue_direction = -nue_direction
    logger.info(
        f"NUE principal direction: {fraction:.1%} of the variance of xi''(A);"
        f" cosine with AS-MSE: {nue_direction @ as_direction:.3g}"
    )
    directions = {
        METHOD_LABELS["as_mse"]: as_direction,
        METHOD_LABELS["mse"]: nue_direction,
    }
    figures_path = step_path(args.recipe, inp.figures_path)
    plot_directions(
        directions,
        epistemic_parameter_labels(),
        figures_path,
        "directions_paper",
        # 4 pt larger than the prettyPlot default (14)
        fontsize=18,
    )
    # Presentation: fonts 3 times larger; the 1500 bars of width 1 are about
    # 0.5 pt wide, a 1 pt outline makes them about 3 times wider. Fewer
    # ticks and taller panels, so that the large labels fit, and a figure 1.5
    # times wider than the paper one
    plot_directions(
        directions,
        epistemic_parameter_labels(),
        figures_path,
        "directions_presentation",
        fontsize=54,
        bar_edge_linewidth=1.0,
        max_ticks=4,
        panel_height=5.0,
        figure_width=18.0,
    )


if __name__ == "__main__":
    main()
