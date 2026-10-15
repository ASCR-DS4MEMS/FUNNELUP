import json
import os
import shutil

import numpy as np

from paper_cases.bnn_common.data import (
    draw_gaussian,
    load_data,
    posterior_stochastic_parameter_file,
)
from paper_cases.bnn_common.embeddings import reconstruction_function
from paper_cases.bnn_common.metrics import (
    chi_losses_reconstructed,
    chi_moments,
    predictive_errors,
)
from paper_cases.bnn_common.training import method_arguments, run_name
from demo.common.pipeline import step_path
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.functions.bnn_chi import BNN_CHI, BNN_CHI_Physical


def main():
    args = method_arguments("Metrics of one embedding method", latent_dim=True)
    run = run_name(args.method, args.latent_dim)
    inp = ri.basic_input(args.recipe)
    assert args.method in inp.methods, f"{args.method} not in {inp.methods}"
    train_recipe = step_path(args.recipe, inp.train_recipe)
    inp_train = ri.basic_input(train_recipe)
    data_recipe = step_path(train_recipe, inp_train.data_recipe)
    analytical_recipe = step_path(args.recipe, inp.analytical_recipe)
    inp_analytical = ri.basic_input(analytical_recipe)

    bnn = BNN_CHI.from_file(posterior_stochastic_parameter_file(data_recipe))
    functional_rhs = BNN_CHI_Physical(bnn)
    mu = bnn.posterior_mu.numpy().astype(np.float64)
    sigma = bnn.posterior_sigma.numpy().astype(np.float64)
    reconstruct = reconstruction_function(
        args.method,
        analytical_folder=step_path(
            analytical_recipe, inp_analytical.embeddings_path
        ),
        model_folder=os.path.join(
            step_path(train_recipe, inp_train.models_path), run
        ),
        mu=mu,
    )
    x_val = load_data(data_recipe)["x_val"]

    # L and L_inf: new xi x all validation inputs
    stochastic_parameters_val = draw_gaussian(
        mu, sigma, inp.n_xi_val, inp.seed_xi_val
    )
    logger.info(
        f"L, L_inf of {run}: {inp.n_xi_val} xi x " f"{x_val.shape[0]} inputs"
    )
    metrics = {
        "method": args.method,
        "latent_dim": args.latent_dim,
        "chi_val": chi_losses_reconstructed(
            functional_rhs,
            stochastic_parameters_val,
            reconstruct(stochastic_parameters_val),
            x_val,
            inp.batch_size_inputs,
        ),
    }
    logger.info(f"\t{metrics['chi_val']}")

    # Predictive distribution of chi at each input
    ensembles = draw_gaussian(
        mu, sigma, 2 * inp.n_ensemble, inp.seed_xi_ensembles
    )
    ensemble_A = ensembles[: inp.n_ensemble]
    ensemble_B = ensembles[inp.n_ensemble :]
    reconstructed_A = reconstruct(ensemble_A)
    x_predictive = x_val[: inp.n_inputs_predictive]
    metrics["errors"] = {
        "noise_floor": predictive_errors(
            functional_rhs,
            ensemble_B,
            ensemble_A,
            x_predictive,
            inp.batch_size_inputs,
        ),
        "embedded": predictive_errors(
            functional_rhs,
            ensemble_B,
            reconstructed_A,
            x_predictive,
            inp.batch_size_inputs,
        ),
    }
    logger.info(f"\t{metrics['errors']}")

    metrics_path = step_path(args.recipe, inp.metrics_path)
    os.makedirs(metrics_path, exist_ok=True)
    shutil.copy(args.recipe, os.path.join(metrics_path, "recipe.yml"))
    output_file = os.path.join(metrics_path, f"{run}.json")
    with open(output_file, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved {output_file}")

    # Mean and std over xi at every validation input, for the figures
    moments_original = chi_moments(
        functional_rhs, ensemble_B, x_val, inp.batch_size_inputs
    )
    moments_embedded = chi_moments(
        functional_rhs, reconstructed_A, x_val, inp.batch_size_inputs
    )
    output_file = os.path.join(metrics_path, f"{run}_moments.npz")
    np.savez(
        output_file,
        mean_original=moments_original["mean"],
        std_original=moments_original["std"],
        mean_embedded=moments_embedded["mean"],
        std_embedded=moments_embedded["std"],
        reconstructed_A=reconstructed_A,
    )
    logger.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
