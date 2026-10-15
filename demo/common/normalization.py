import numpy as np
import torch


def chi_variance_over_xi(
    functional_rhs,
    stochastic_parameters: np.ndarray,
    feature_parameters: np.ndarray,
    batch_size: int = 1024,
) -> float:
    """E_s[Var_xi(chi(s, xi))]: variance of chi over xi at each feature,
    averaged over the features. It is the order of the loss of an embedding
    that ignores xi, the scale used to normalize the training loss.

    Parameters
    ----------
    functional_rhs : torch.nn.Module
        chi, forward((n_xi, D), (n_s, n_feature)) -> (n_xi, n_s).
    stochastic_parameters : np.ndarray
        Draws of xi from p_xi, shape (n_xi, D).
    feature_parameters : np.ndarray
        Recorded training features, shape (n_s, n_feature).
    batch_size : int
        Number of features per evaluation of chi.

    Returns
    -------
    variance : float
        Mean over the features of the variance over xi.
    """
    variance_sum = 0.0
    for start in range(0, feature_parameters.shape[0], batch_size):
        with torch.no_grad():
            chi = functional_rhs(
                torch.Tensor(stochastic_parameters),
                torch.Tensor(feature_parameters[start : start + batch_size]),
            )
        chi = chi.cpu().numpy().astype(np.float64)
        variance_sum += float(np.sum(np.var(chi, axis=0)))
    variance = variance_sum / feature_parameters.shape[0]
    assert variance > 0, "chi does not depend on xi at these features"
    return variance


def normalized_loss_weights(
    loss_weights: list[float], chi_variance: float
) -> list[float]:
    """Weights of the training loss with the chi term divided by
    chi_variance, so that a loss of 1 is about that of an embedding that
    ignores xi."""
    return [loss_weights[0], loss_weights[1] / chi_variance]
