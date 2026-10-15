import argparse

import numpy as np

from paper_cases.bnn_common.data import draw_gaussian, load_data


def method_arguments(
    description: str,
    methods: list[str] | None = None,
    latent_dim: bool = False,
) -> argparse.Namespace:
    """Parse the recipe path and the embedding method (--method), one of
    methods (None: checked by the caller against its recipe), and, with
    latent_dim, the dimension d of the embedding (--latent_dim)."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("recipe", help="recipe of this step")
    parser.add_argument(
        "--method", choices=methods, required=True, help="embedding method"
    )
    if latent_dim:
        parser.add_argument(
            "--latent_dim",
            type=int,
            required=True,
            help="dimension d of the embedding",
        )
    return parser.parse_args()


def run_name(method: str, latent_dim: int) -> str:
    """Name of the run of a method at the embedding dimension latent_dim
    (folders of the HPO, the model and the metrics)."""
    return f"{method}_d_{latent_dim}"


def load_training_data(
    data_recipe: str, inp, mu: np.ndarray, sigma: np.ndarray
) -> dict:
    """Features and fixed xi pools of a learned embedding.

    Parameters
    ----------
    data_recipe : str
        Path of the data-step recipe.
    inp : recipe
        Training recipe (n_test_inputs_training, n_xi_test, seed_xi_test,
        n_xi_lbfgs, seed_xi_lbfgs).
    mu, sigma : np.ndarray
        Mean and standard deviation of the Gaussian of the training xi
        (p_xi, or N(0, I) for standardized fluctuations), shape (D,).

    Returns
    -------
    inputs : dict
        ``feature_parameters_train`` (all train inputs),
        ``feature_parameters_test`` (the first n_test_inputs_training test
        inputs), ``stochastic_parameters_test`` and
        ``stochastic_parameters_lbfgs`` (fixed pools).
    """
    data = load_data(data_recipe)
    inputs = {
        "feature_parameters_train": data["x_train"],
        "feature_parameters_test": data["x_test"][
            : inp.n_test_inputs_training
        ],
        "stochastic_parameters_test": draw_gaussian(
            mu, sigma, inp.n_xi_test, inp.seed_xi_test
        ),
        "stochastic_parameters_lbfgs": draw_gaussian(
            mu, sigma, inp.n_xi_lbfgs, inp.seed_xi_lbfgs
        ),
    }
    return inputs

