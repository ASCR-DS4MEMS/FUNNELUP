import numpy as np
import torch
from scipy.stats import wasserstein_distance

from cases.common.data_loaders import make_data_loader
from funnelup.model.loss import mse_loss


def coverage(features_visited: np.ndarray, features_train: np.ndarray) -> dict:
    """Compare visited features with the range of the training features.

    Parameters
    ----------
    features_visited : np.ndarray
        Features visited by a model, shape (n_visited, n_s).
    features_train : np.ndarray
        Training features, shape (n_train, n_s).

    Returns
    -------
    result : dict
        ``train_min``, ``train_max``, ``visited_min``, ``visited_max``: per
        feature bounds, shape (n_s,). ``fraction_outside``: fraction of
        visited points with at least one feature outside the training range.
    """
    assert features_visited.ndim == 2, "expected (n_visited, n_s)"
    assert features_train.ndim == 2, "expected (n_train, n_s)"
    assert (
        features_visited.shape[1] == features_train.shape[1]
    ), "visited and training features have different n_s"
    assert np.all(np.isfinite(features_visited)), "non-finite visited features"
    assert np.all(np.isfinite(features_train)), "non-finite training features"

    train_min = np.amin(features_train, axis=0)
    train_max = np.amax(features_train, axis=0)
    below = features_visited < train_min[None, :]
    above = features_visited > train_max[None, :]
    outside = np.any(below | above, axis=1)

    result = {
        "train_min": train_min,
        "train_max": train_max,
        "visited_min": np.amin(features_visited, axis=0),
        "visited_max": np.amax(features_visited, axis=0),
        "fraction_outside": float(np.mean(outside)),
    }
    return result


def w1_per_qoi(qoi_a: np.ndarray, qoi_b: np.ndarray) -> np.ndarray:
    """1-Wasserstein distance between two ensembles, one QoI at a time.

    Parameters
    ----------
    qoi_a : np.ndarray
        First ensemble, shape (M_a, n_qoi).
    qoi_b : np.ndarray
        Second ensemble, shape (M_b, n_qoi).

    Returns
    -------
    w1 : np.ndarray
        W1 distance for each QoI, shape (n_qoi,).
    """
    assert qoi_a.ndim == 2, f"expected (M, n_qoi), got {qoi_a.shape}"
    assert qoi_b.ndim == 2, f"expected (M, n_qoi), got {qoi_b.shape}"
    assert qoi_a.shape[1] == qoi_b.shape[1], "different number of QoIs"
    assert np.all(np.isfinite(qoi_a)), "qoi_a has non-finite values"
    assert np.all(np.isfinite(qoi_b)), "qoi_b has non-finite values"

    n_qoi = qoi_a.shape[1]
    w1 = np.zeros(n_qoi)
    for i_qoi in range(n_qoi):
        w1[i_qoi] = wasserstein_distance(qoi_a[:, i_qoi], qoi_b[:, i_qoi])
    return w1


def moment_errors(qoi_reference: np.ndarray, qoi_compared: np.ndarray) -> dict:
    """Errors in the mean and standard deviation of each QoI, normalized by
    the standard deviation (and, for the mean, also by the mean) of the
    reference ensemble.

    Parameters
    ----------
    qoi_reference : np.ndarray
        Reference ensemble (full model), shape (M_ref, n_qoi).
    qoi_compared : np.ndarray
        Compared ensemble, shape (M_cmp, n_qoi). A single sample (point mass)
        is allowed.

    Returns
    -------
    errors : dict
        ``mean_error`` = |mean_ref - mean_cmp| / std_ref,
        ``relative_mean_error`` = |mean_ref - mean_cmp| / |mean_ref| and
        ``std_error`` = |std_ref - std_cmp| / std_ref, each of shape (n_qoi,).
    """
    assert qoi_reference.ndim == 2, "expected (M, n_qoi)"
    assert qoi_compared.ndim == 2, "expected (M, n_qoi)"
    assert qoi_reference.shape[1] == qoi_compared.shape[1], "different n_qoi"
    assert np.all(np.isfinite(qoi_reference)), "non-finite qoi_reference"
    assert np.all(np.isfinite(qoi_compared)), "non-finite qoi_compared"

    # Population std (ddof=0), so that a point mass has std 0
    std_reference = np.std(qoi_reference, axis=0)
    std_compared = np.std(qoi_compared, axis=0)
    assert np.all(std_reference > 0), "a reference QoI has zero spread"
    mean_reference = np.mean(qoi_reference, axis=0)
    assert np.all(mean_reference != 0), "a reference QoI has zero mean"
    mean_difference = mean_reference - np.mean(qoi_compared, axis=0)
    errors = {
        "mean_error": np.abs(mean_difference) / std_reference,
        "relative_mean_error": (
            np.abs(mean_difference) / np.abs(mean_reference)
        ),
        "std_error": np.abs(std_reference - std_compared) / std_reference,
    }
    return errors


def chi_losses(
    model: torch.nn.Module,
    functional_rhs: torch.nn.Module,
    stochastic_parameters: np.ndarray,
    feature_parameters: np.ndarray,
    batch_size: int,
) -> dict:
    """L and L_inf of chi on all stochastic parameters x all features,
    computed by compute_test_loss.

    Parameters
    ----------
    model : FunctionalParametersEncoder
        Embedding trained with mse_loss.
    functional_rhs : torch.nn.Module
        Intermediate quantity chi.
    stochastic_parameters : np.ndarray
        Stochastic parameters xi, shape (n_xi, D).
    feature_parameters : np.ndarray
        Features s, shape (n_points, n_s).
    batch_size : int
        Number of features per batch.

    Returns
    -------
    losses : dict
        ``L`` (mean squared error of chi) and ``L_inf`` (mean over xi of the
        maximum squared error over features).
    """
    assert model.loss_fn == mse_loss, "L is the mse term of mse_loss"
    data_loader = make_data_loader(
        feature_parameters, batch_size, shuffle=False
    )
    test_losses = model.compute_test_loss(
        test_data_loader=data_loader,
        loss_fn=mse_loss,
        functional_rhs=functional_rhs,
        verbose=False,
        loss_weights=[0.0, 1.0],
        enable_mps=False,
        enable_cuda=False,
        stochastic_parameters=torch.from_numpy(stochastic_parameters),
    )
    # mse_loss gives (loss, weighted mse of xi, weighted mse of chi,
    # unweighted mse of xi, unweighted mse of chi), then L_inf
    losses = {"L": test_losses[4], "L_inf": test_losses[5]}
    return losses
