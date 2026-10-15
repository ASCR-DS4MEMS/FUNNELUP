import os

import numpy as np
from prettyPlot.plotting import plt, pretty_labels, pretty_legend

from cases.common.pipeline import (
    model_folder,
    run_arguments,
    run_name,
    step_path,
)
from cases.common.sa_channel import AUG_MODES
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def main():
    args = run_arguments(
        "Test L and L_inf during the training of one run",
        aug_modes=AUG_MODES,
        latent_dim=True,
    )
    inp = ri.basic_input(args.recipe)
    train_recipe = step_path(args.recipe, inp.train_recipe)
    name = run_name(args.n_feat, args.test_solves, args.aug, args.latent_dim)
    log_folder = model_folder(train_recipe, name)
    # Recipe of the run itself, in case the step recipe changed since
    inp_run = ri.basic_input(os.path.join(log_folder, "recipe.yml"))
    test_loss_file = os.path.join(log_folder, "test_loss.csv")
    with open(test_loss_file) as f:
        columns = f.readline().strip().split(";")
    test_loss = np.loadtxt(test_loss_file, delimiter=";", skiprows=1, ndmin=2)
    # One row at the end of each Adamax epoch, then one per LBFGS step; the
    # LBFGS steps are numbered after the Adamax steps. L is the unweighted
    # mean squared error of chi
    steps = test_loss[:, columns.index("step")]
    loss_L = test_loss[:, columns.index("unweighted_mse_out")]
    loss_Linf = test_loss[:, columns.index("unweighted_linf_out")]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(steps, loss_L, color="k", label=r"$L$")
    ax.plot(
        steps,
        loss_Linf,
        color="b",
        linestyle="--",
        label=r"$L_\infty$",
    )
    ax.axvline(
        inp_run.num_steps_adam,
        color="gray",
        linestyle=":",
        label="Adamax | LBFGS",
    )
    ax.set_yscale("log")
    pretty_labels(
        "Step (Adamax, then LBFGS)",
        "Test loss",
        ax=ax,
        grid=False,
        fontname="Times",
    )
    pretty_legend(ax=ax, fontname="Times")

    figures_path = step_path(args.recipe, inp.figures_path)
    os.makedirs(figures_path, exist_ok=True)
    for extension in ["pdf", "png"]:
        figure_file = os.path.join(
            figures_path, f"test_loss_{name}.{extension}"
        )
        fig.savefig(figure_file, bbox_inches="tight")
        logger.info(f"Saved {figure_file}")
    plt.close(fig)


if __name__ == "__main__":
    main()
