import json
import os

import numpy as np
from prettyPlot.plotting import plt, pretty_labels, pretty_legend

from cases.common.pipeline import run_arguments, run_name, step_path
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri

# Fonts 7 pt larger than the prettyPlot defaults (labels 14, legend 13)
FONT_SIZE = 21
LEGEND_FONT_SIZE = 20


def main():
    args = run_arguments("W1 vs QoI time of one run")
    inp = ri.basic_input(args.recipe)
    name = run_name(args.n_feat, args.test_solves, args.aug)
    metrics_file = os.path.join(
        step_path(args.recipe, inp.metrics_path), f"{name}.json"
    )
    with open(metrics_file) as f:
        metrics = json.load(f)
    taus = np.array(metrics["taus"])
    # W1 against the full model on B, one row per tau, columns x, y, z
    w1 = {}
    for compared_name in ["embedded", "noise_floor", "collapsed"]:
        values = np.array(metrics["errors"][compared_name]["w1"])
        w1[compared_name] = values.reshape(len(taus), 3)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i_component, component in enumerate(["x", "y", "z"]):
        ax = axes[i_component]
        ax.plot(
            taus,
            w1["embedded"][:, i_component],
            "o-",
            color="b",
            label="Embedded",
        )
        ax.plot(
            taus,
            w1["noise_floor"][:, i_component],
            "s--",
            color="k",
            label="Noise floor",
        )
        ax.plot(
            taus,
            w1["collapsed"][:, i_component],
            "^:",
            color="gray",
            label="Collapsed input",
        )
        ax.set_yscale("log")
        pretty_labels(
            r"$\tau$",
            f"$W_1$ of ${component}(\\tau)$",
            ax=ax,
            grid=False,
            fontname="Times",
            fontsize=FONT_SIZE,
        )
    # Legend above the panels, one row: it hides no curve
    pretty_legend(
        ax=axes[0],
        fontname="Times",
        fontsize=LEGEND_FONT_SIZE,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=3,
    )

    figures_path = step_path(args.recipe, inp.figures_path)
    os.makedirs(figures_path, exist_ok=True)
    for extension in ["pdf", "png"]:
        figure_file = os.path.join(figures_path, f"w1_tau_{name}.{extension}")
        fig.savefig(figure_file, bbox_inches="tight")
        logger.info(f"Saved {figure_file}")
    plt.close(fig)


if __name__ == "__main__":
    main()
