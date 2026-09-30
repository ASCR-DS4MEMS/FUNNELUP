import numpy as np
from scipy.stats import wasserstein_distance


def _check_chi_pair(chi_full: np.ndarray, chi_embedded: np.ndarray):
    """Assert that two chi arrays are 2D, finite and of equal shape."""
    assert chi_full.ndim == 2, f"expected (n_xi, n_s), got {chi_full.shape}"
    assert (
        chi_full.shape == chi_embedded.shape
    ), f"shape mismatch {chi_full.shape} vs {chi_embedded.shape}"
    assert np.all(np.isfinite(chi_full)), "chi_full has non-finite values"
    assert np.all(np.isfinite(chi_embedded)), "chi_embedded is non-finite"


def loss_L(chi_full: np.ndarray, chi_embedded: np.ndarray) -> float:
    """Mean squared error of chi over inputs and features.

    Parameters
    ----------
    chi_full : np.ndarray
        chi(s, xi), shape (n_xi, n_features).
    chi_embedded : np.ndarray
        chi(s, xi''), shape (n_xi, n_features).

    Returns
    -------
    loss : float
        Mean over xi and features of the squared error.
    """
    _check_chi_pair(chi_full, chi_embedded)
    squared_error = (chi_full - chi_embedded) ** 2
    loss = float(np.mean(squared_error))
    return loss


def loss_Linf(chi_full: np.ndarray, chi_embedded: np.ndarray) -> float:
    """Mean over inputs of the maximum squared error of chi over features.

    Parameters
    ----------
    chi_full : np.ndarray
        chi(s, xi), shape (n_xi, n_features).
    chi_embedded : np.ndarray
        chi(s, xi''), shape (n_xi, n_features).

    Returns
    -------
    loss : float
        Mean over xi of the max over features of the squared error.
    """
    _check_chi_pair(chi_full, chi_embedded)
    squared_error = (chi_full - chi_embedded) ** 2
    # The sup over the feature set is estimated by the max over the
    # available features
    max_over_features = np.amax(squared_error, axis=1)
    loss = float(np.mean(max_over_features))
    return loss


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
