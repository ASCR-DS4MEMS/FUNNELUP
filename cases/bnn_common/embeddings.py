import numpy as np
import torch

from cases.common.pipeline import load_embedding

# Analytical embeddings: NSR and SNR keep one parameter; AS keeps one active
# direction, computed from a scalarization of the BNN output over the inputs
# (its mean, or its mean squared error against the data)
AS_SCALARIZATIONS = ["mean", "mse"]
ANALYTICAL_METHODS = ["nsr", "snr"] + [f"as_{s}" for s in AS_SCALARIZATIONS]


def reconstruct_nsr_snr(
    stochastic_parameters: np.ndarray, mu: np.ndarray, i_kept: int
) -> np.ndarray:
    """Reconstruct xi with the NSR or SNR embedding, which keeps a single
    parameter: every parameter is set to its posterior mean, except the kept
    one, which keeps its value in xi.
    """
    reconstructed = np.tile(mu, (stochastic_parameters.shape[0], 1))
    reconstructed[:, i_kept] = stochastic_parameters[:, i_kept]
    return reconstructed


def reconstruct_active_subspace(
    stochastic_parameters: np.ndarray, mu: np.ndarray, W: np.ndarray
) -> np.ndarray:
    """Reconstruct xi with the active-subspace embedding: project its
    deviation from the posterior mean onto the active directions (the
    columns of W, shape (D, d)) and add the mean back, i.e.
    xi'' = mu + W W^T (xi - mu)."""
    latent = (stochastic_parameters - mu) @ W
    return mu + latent @ W.T


def reconstruct_neural_embedding(
    model, stochastic_parameters: np.ndarray, batch_size: int = 1024
) -> np.ndarray:
    """Reconstruct xi with a trained neural embedding: encode then decode
    each xi (the model's forward pass), in batches of batch_size, and return
    the result as a float64 array."""
    reconstructed = []
    with torch.no_grad():
        for start in range(0, stochastic_parameters.shape[0], batch_size):
            batch = torch.Tensor(
                stochastic_parameters[start : start + batch_size]
            )
            reconstructed.append(model(batch).cpu().numpy())
    return np.concatenate(reconstructed).astype(np.float64)


def reconstruction_function(
    method: str,
    analytical_folder: str,
    model_folder: str,
    mu: np.ndarray,
):
    """Build the function that reconstructs xi with one embedding method.

    That way every method goes through the same metrics.

    Parameters
    ----------
    method : str
        One of ANALYTICAL_METHODS or "mse".
    analytical_folder : str
        Folder of the analytical embeddings (<method>.npz).
    model_folder : str
        Folder of the trained model of a learned method.
    mu : np.ndarray
        Mean of p_xi, shape (D,).

    Returns
    -------
    reconstruct : callable
        stochastic parameters (n, D) -> reconstructed (n, D).
    """
    if method in ["nsr", "snr"]:
        i_kept = int(np.load(f"{analytical_folder}/{method}.npz")["i_kept"])

        def reconstruct(stochastic_parameters):
            return reconstruct_nsr_snr(stochastic_parameters, mu, i_kept)

    elif method in ANALYTICAL_METHODS:
        W = np.load(f"{analytical_folder}/{method}.npz")["W"]

        def reconstruct(stochastic_parameters):
            return reconstruct_active_subspace(stochastic_parameters, mu, W)

    elif method == "mse":
        model = load_embedding(model_folder, "mse")

        def reconstruct(stochastic_parameters):
            return reconstruct_neural_embedding(model, stochastic_parameters)

    else:
        raise ValueError(f"Unknown method {method}")
    return reconstruct


def principal_direction(reconstructed: np.ndarray) -> tuple[np.ndarray, float]:
    """First principal direction of reconstructed xi'' (the direction along
    which a learned embedding varies xi''), unit norm.

    Parameters
    ----------
    reconstructed : np.ndarray
        xi'' of an ensemble, shape (n, D).

    Returns
    -------
    direction : np.ndarray
        Unit vector, shape (D,) (sign arbitrary).
    fraction : float
        Fraction of the variance of xi'' along it.
    """
    centered = reconstructed - reconstructed.mean(axis=0)
    _, singular_values, right_vectors = np.linalg.svd(
        centered, full_matrices=False
    )
    fraction = float(singular_values[0] ** 2 / np.sum(singular_values**2))
    return right_vectors[0], fraction
