import os

import numpy as np

from demo.common.pipeline import step_path
from funnelup.basicutilityc import ReadInput as ri
from funnelup.functions.bnn_chi import inv_scale_input
from funnelup.functions.bnn_chi_ale import BNN_CHI_ALE
from paper_cases.bnn_common.data import (
    load_data,
    posterior_stochastic_parameter_file,
)
from paper_cases.bnn_common.figures import (
    plot_conditional_averages,
    plot_parameter_bars,
    plot_parity,
)
from paper_cases.bnn_common.parameters import aleatoric_parameter_labels
from paper_cases.bnn_common.training import method_arguments


def main():
    args = method_arguments("Figures of one embedding method")
    inp = ri.basic_input(args.recipe)
    assert args.method in inp.methods, f"{args.method} not in {inp.methods}"
    train_recipe = step_path(args.recipe, inp.train_recipe)
    data_recipe = step_path(
        train_recipe, ri.basic_input(train_recipe).data_recipe
    )
    moments = np.load(
        os.path.join(
            step_path(args.recipe, inp.metrics_path),
            f"{args.method}_moments.npz",
        )
    )
    original = {
        "mean": moments["mean_original"],
        "std": moments["std_original"],
    }
    embedded = {
        "mean": moments["mean_embedded"],
        "std": moments["std_embedded"],
    }
    figures_path = step_path(args.recipe, inp.figures_path)

    # Mean and std of chi over xi at every validation input
    plot_parity(original, embedded, figures_path, f"parity_{args.method}")
    x_val_physical = inv_scale_input(load_data(data_recipe)["x_val"])
    plot_conditional_averages(
        x_val_physical,
        original,
        embedded,
        figures_path,
        f"conditional_{args.method}",
    )

    # Parameter space: p_xi vs the reconstructed xi''(A)
    p_xi = (
        BNN_CHI_ALE.from_file(posterior_stochastic_parameter_file(data_recipe))
        .make_joint_posterior()
        .base_dist
    )
    plot_parameter_bars(
        p_xi.loc.numpy(),
        p_xi.scale.numpy(),
        moments["reconstructed_A"],
        aleatoric_parameter_labels(),
        figures_path,
        f"parameters_{args.method}",
    )


if __name__ == "__main__":
    main()
