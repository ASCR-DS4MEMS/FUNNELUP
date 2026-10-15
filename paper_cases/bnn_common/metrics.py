import numpy as np
import torch
from scipy.stats import wasserstein_distance


def evaluate_chi(
    functional_rhs,
    stochastic_parameters: np.ndarray,
    feature_parameters: np.ndarray,
) -> np.ndarray:
    """Compute chi at every xi at every input
    shape (n_xi, n_x), float64."""
    with torch.no_grad():
        chi = functional_rhs(
            torch.Tensor(stochastic_parameters),
            torch.Tensor(feature_parameters),
        )
    return chi.cpu().numpy().astype(np.float64)


def chi_losses_reconstructed(
    functional_rhs,
    stochastic_parameters: np.ndarray,
    reconstructed: np.ndarray,
    feature_parameters: np.ndarray,
    batch_size: int,
) -> dict:
    """L and L_inf of chi between xi and its reconstruction xi'', on all xi x
    all features.

    L is the mean over xi and features of (chi(s, xi) - chi(s, xi''))^2;
    L_inf is the mean over xi of the maximum over features of that squared
    error (the definitions of compute_test_loss in the other cases).

    Parameters
    ----------
    functional_rhs : torch.nn.Module
        chi, forward((n_xi, D), (n_x, n_s)) -> (n_xi, n_x).
    stochastic_parameters : np.ndarray
        xi, shape (n_xi, D).
    reconstructed : np.ndarray
        xi'', shape (n_xi, D).
    feature_parameters : np.ndarray
        Features (network inputs), shape (n_x, n_s).
    batch_size : int
        Number of features per batch.

    Returns
    -------
    losses : dict
        ``L`` and ``L_inf``.
    """
    n_xi = stochastic_parameters.shape[0]
    sum_squared_error = 0.0
    max_squared_error = np.zeros(n_xi)
    for start in range(0, feature_parameters.shape[0], batch_size):
        batch = feature_parameters[start : start + batch_size]
        squared_error = (
            evaluate_chi(functional_rhs, stochastic_parameters, batch)
            - evaluate_chi(functional_rhs, reconstructed, batch)
        ) ** 2
        sum_squared_error += np.sum(squared_error)
        max_squared_error = np.maximum(
            max_squared_error, np.amax(squared_error, axis=1)
        )
    losses = {
        "L": float(sum_squared_error / (n_xi * feature_parameters.shape[0])),
        "L_inf": float(np.mean(max_squared_error)),
    }
    return losses


def chi_moments(
    functional_rhs,
    stochastic_parameters: np.ndarray,
    feature_parameters: np.ndarray,
    batch_size: int,
) -> dict:
    """Mean and standard deviation over xi of chi at each input.

    Returns
    -------
    moments : dict
        ``mean`` and ``std``, shape (n_x,).
    """
    means = []
    stds = []
    for start in range(0, feature_parameters.shape[0], batch_size):
        chi = evaluate_chi(
            functional_rhs,
            stochastic_parameters,
            feature_parameters[start : start + batch_size],
        )
        means.append(np.mean(chi, axis=0))
        stds.append(np.std(chi, axis=0))
    moments = {"mean": np.concatenate(means), "std": np.concatenate(stds)}
    return moments


def predictive_errors(
    functional_rhs,
    stochastic_parameters_reference: np.ndarray,
    stochastic_parameters_compared: np.ndarray,
    feature_parameters: np.ndarray,
    batch_size: int,
) -> dict:
    """Errors of the predictive distribution of chi at each input x, between
    two ensembles of xi, averaged over x: squared error of the mean over xi,
    squared error of the standard deviation over xi, and W1 between the two
    samples of chi(x, .).

    Parameters
    ----------
    functional_rhs : torch.nn.Module
        chi, forward((n_xi, D), (n_x, n_s)) -> (n_xi, n_x).
    stochastic_parameters_reference : np.ndarray
        Reference ensemble (original xi), shape (M, D).
    stochastic_parameters_compared : np.ndarray
        Compared ensemble (independent original xi for the noise floor, or
        xi''), shape (M, D).
    feature_parameters : np.ndarray
        Inputs x, shape (n_x, n_s).
    batch_size : int
        Number of inputs per batch.

    Returns
    -------
    errors : dict
        ``mse_mean``, ``mse_std`` and ``w1`` (mean over x).
    """
    squared_error_mean = []
    squared_error_std = []
    w1 = []
    for start in range(0, feature_parameters.shape[0], batch_size):
        batch = feature_parameters[start : start + batch_size]
        chi_reference = evaluate_chi(
            functional_rhs, stochastic_parameters_reference, batch
        )
        chi_compared = evaluate_chi(
            functional_rhs, stochastic_parameters_compared, batch
        )
        squared_error_mean.append(
            (np.mean(chi_reference, axis=0) - np.mean(chi_compared, axis=0))
            ** 2
        )
        squared_error_std.append(
            (np.std(chi_reference, axis=0) - np.std(chi_compared, axis=0)) ** 2
        )
        for i_x in range(batch.shape[0]):
            w1.append(
                wasserstein_distance(
                    chi_reference[:, i_x], chi_compared[:, i_x]
                )
            )
    errors = {
        "mse_mean": float(np.mean(np.concatenate(squared_error_mean))),
        "mse_std": float(np.mean(np.concatenate(squared_error_std))),
        "w1": float(np.mean(w1)),
    }
    return errors


def relative_moment_errors(errors: dict, moments: dict, n_inputs: int) -> dict:
    """Relative errors (%) of the mean and standard deviation of chi over
    xi: 100 * MSE / mean(reference^2), over the inputs of the MSE.

    Parameters
    ----------
    errors : dict
        ``mse_mean`` and ``mse_std`` of predictive_errors.
    moments : dict
        ``mean_original`` and ``std_original``: moments of the reference
        ensemble (B) at the validation inputs, whose first n_inputs are the
        inputs of the MSE.
    n_inputs : int
        Number of inputs of the MSE (n_inputs_predictive).

    Returns
    -------
    relative : dict
        ``rel_mean`` and ``rel_std`` (%).
    """
    relative = {}
    for moment in ["mean", "std"]:
        reference = moments[f"{moment}_original"][:n_inputs]
        relative[f"rel_{moment}"] = float(
            100.0 * errors[f"mse_{moment}"] / np.mean(reference**2)
        )
    return relative
