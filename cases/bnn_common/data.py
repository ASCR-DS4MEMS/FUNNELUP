import os

import numpy as np

from cases.common.pipeline import step_path
from funnelup.basicutilityc import ReadInput as ri


def load_data(data_recipe: str) -> dict:
    """Input subsets of the data step (1.data): ``x_train``, ``y_train``,
    ``x_test``, ``y_test``, ``x_val``, ``y_val`` (scaled inputs (n, 10) and
    outputs (n,))."""
    inp = ri.basic_input(data_recipe)
    data_file = os.path.join(
        step_path(data_recipe, inp.data_path), "features.npz"
    )
    assert os.path.exists(data_file), f"{data_file} not found, run 1.data"
    return dict(np.load(data_file))


def posterior_stochastic_parameter_file(data_recipe: str) -> str:
    """File of the posterior of the stochastic parameters (the BNN weights,
    mean-field Gaussian) named in the data recipe."""
    inp = ri.basic_input(data_recipe)
    return step_path(data_recipe, inp.posterior_stochastic_parameter_file)


def draw_gaussian(
    mu: np.ndarray, sigma: np.ndarray, n_samples: int, seed: int
) -> np.ndarray:
    """Seeded draw of n_samples xi from the mean-field Gaussian N(mu,
    diag(sigma^2)), shape (n_samples, D)."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n_samples, mu.shape[0]))
    return mu + sigma * noise
