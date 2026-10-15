import os

import corner
import numpy as np
from prettyPlot.plotting import plt

from cases.common.pipeline import run_arguments, run_name, step_path
from cases.common.sa_channel import AUG_MODES
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def main():
    args = run_arguments(
        "Corner plots of xi and xi'' of one run",
        aug_modes=AUG_MODES,
        latent_dim=True,
    )
    inp = ri.basic_input(args.recipe)
    name = run_name(args.n_feat, args.test_solves, args.aug, args.latent_dim)
    propagation_path = step_path(args.recipe, inp.propagation_path)
    embedded = np.load(os.path.join(propagation_path, f"embedded_{name}.npz"))
    # xi of the ensemble A and its reconstruction xi'' = g_dagger(g(xi))
    stochastic_parameters = embedded["xi_original"]
    reconstructed = embedded["stochastic_parameters"]

    # Same ranges in both panels, covering xi and xi''
    all_samples = np.concatenate((stochastic_parameters, reconstructed))
    low = np.amin(all_samples, axis=0)
    high = np.amax(all_samples, axis=0)
    padding = 0.05 * (high - low)
    ranges = []
    for i_dim in range(all_samples.shape[1]):
        dim_low = low[i_dim] - padding[i_dim]
        dim_high = high[i_dim] + padding[i_dim]
        ranges.append((dim_low, dim_high))

    labels = [r"$\sigma$", r"$c_{b1}$", r"$c_{b2}$", r"$c_{w2}$", r"$c_{w3}$"]
    n_dim = len(labels)
    fig = plt.figure(figsize=(16, 8))
    subfigures = fig.subfigures(1, 2)
    for subfigure, samples, title in [
        (subfigures[0], stochastic_parameters, r"$\xi$"),
        (subfigures[1], reconstructed, r"$\xi''$"),
    ]:
        subfigure.subplots(n_dim, n_dim)
        corner.corner(
            samples,
            fig=subfigure,
            labels=labels,
            range=ranges,
            plot_contours=False,
            plot_density=False,
            data_kwargs={"alpha": 0.5},
        )
        subfigure.suptitle(title)

    figures_path = step_path(args.recipe, inp.figures_path)
    os.makedirs(figures_path, exist_ok=True)
    for extension in ["pdf", "png"]:
        figure_file = os.path.join(figures_path, f"corner_{name}.{extension}")
        fig.savefig(figure_file, bbox_inches="tight")
        logger.info(f"Saved {figure_file}")
    plt.close(fig)


if __name__ == "__main__":
    main()
