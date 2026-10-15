import argparse
import os
import shutil

import numpy as np
import torch

from paper_cases.bnn_common.data import (
    draw_gaussian,
    load_data,
    posterior_stochastic_parameter_file,
)
from paper_cases.bnn_common.embeddings import AS_SCALARIZATIONS
from demo.common.pipeline import step_path
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.functions.bnn_chi import inv_scale_output_lrm
from funnelup.functions.bnn_chi_ale import BNN_CHI_ALE
from funnelup.utils.active_subspace import (
    Scalarization,
    compute_active_subspace_gradients,
)

# Scalarizations that compare the output with the data
SCALARIZATIONS_WITH_DATA = ["mse"]


def main():
    parser = argparse.ArgumentParser(description="Analytical embeddings")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    data_recipe = step_path(args.recipe, inp.data_recipe)
    embeddings_path = step_path(args.recipe, inp.embeddings_path)
    os.makedirs(embeddings_path, exist_ok=True)
    shutil.copy(args.recipe, os.path.join(embeddings_path, "recipe.yml"))

    functional_rhs = BNN_CHI_ALE.from_file(
        posterior_stochastic_parameter_file(data_recipe)
    )
    # p_xi: mean-field Gaussian of the 1523 parameters (shared hidden
    # weights, mu- and sigma-head output layers, w_ale ~ N(0, 1))
    p_xi = functional_rhs.make_joint_posterior().base_dist
    mu = p_xi.loc.numpy().astype(np.float64)
    sigma = p_xi.scale.numpy().astype(np.float64)

    # NSR and SNR: keep the parameter with the largest noise-to-signal
    # (sigma / |mu|) or signal-to-noise (|mu| / sigma) ratio
    ratios = {
        "nsr": sigma / (np.abs(mu) + 1e-8),
        "snr": np.abs(mu) / (sigma + 1e-8),
    }
    for method in ratios:
        i_kept = int(np.argmax(ratios[method]))
        logger.info(f"{method}: parameter {i_kept} kept")
        np.savez(
            os.path.join(embeddings_path, f"{method}.npz"),
            i_kept=i_kept,
            ratio=ratios[method],
        )

    # Active subspaces: leading eigenvectors of the gradient covariance
    # Same inputs as the training of the learned embeddings
    data = load_data(data_recipe)
    x_scaled = data["x_train"].astype(np.float32)
    y_physical = torch.from_numpy(
        inv_scale_output_lrm(data["y_train"].astype(np.float32), x_scaled)
    )
    weight_samples = torch.Tensor(
        draw_gaussian(mu, sigma, inp.n_as_weight_samples, inp.seed_as)
    )
    for scalarization in AS_SCALARIZATIONS:
        if scalarization in SCALARIZATIONS_WITH_DATA:
            y_true = y_physical
        else:
            y_true = None
        gradients = compute_active_subspace_gradients(
            functional_rhs,
            weight_samples,
            torch.from_numpy(x_scaled),
            Scalarization[scalarization.upper()],
            y_true=y_true,
        )
        covariance = gradients.T @ gradients / gradients.shape[0]
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        # Descending order; d = 1 active direction
        eigenvalues = eigenvalues[::-1].copy()
        W = eigenvectors[:, ::-1][:, :1].copy()
        logger.info(f"as_{scalarization}: top eigenvalues {eigenvalues[:3]}")
        np.savez(
            os.path.join(embeddings_path, f"as_{scalarization}.npz"),
            W=W,
            eigenvalues=eigenvalues,
        )
    logger.info(f"Saved the embeddings in {embeddings_path}")


if __name__ == "__main__":
    main()
