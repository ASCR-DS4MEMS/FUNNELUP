import numpy as np


def augment_features(
    train_feature_parameters: np.ndarray,
    n_synthetic: int,
    noise_magnitude: float,
) -> np.ndarray:
    """Create synthetic training features by perturbing recorded ones.

    Each synthetic point is a recorded point, drawn with replacement, plus
    uniform noise in [-a, a], where a is noise_magnitude times the range
    (max - min) of the recorded values of that feature. The synthetic points
    are meant to be appended to the recorded training features later

    Parameters
    ----------
    train_feature_parameters : np.ndarray
        Recorded training features, shape (n_points, n_s).
    n_synthetic : int
        Number of synthetic points.
    noise_magnitude : float
        Noise half-width as a fraction of the feature range.

    Returns
    -------
    synthetic_feature_parameters : np.ndarray
        Synthetic features only, shape (n_synthetic, n_s), to append to
        train_feature_parameters.
    """
    assert train_feature_parameters.ndim == 2, "expected (n_points, n_s)"
    assert np.all(np.isfinite(train_feature_parameters)), "non-finite input"
    assert n_synthetic >= 0, "n_synthetic must be >= 0"
    assert noise_magnitude >= 0, "noise_magnitude must be >= 0"

    feature_range = np.amax(train_feature_parameters, axis=0) - np.amin(
        train_feature_parameters, axis=0
    )
    if noise_magnitude > 0 and n_synthetic > 0:
        assert np.all(
            feature_range > 0
        ), "a feature is constant: its range is 0, so no noise can be added"
    half_width = noise_magnitude * feature_range

    n_points = train_feature_parameters.shape[0]
    source_indices = np.random.randint(0, n_points, size=n_synthetic)
    noise = np.random.uniform(
        low=-1.0,
        high=1.0,
        size=(n_synthetic, train_feature_parameters.shape[1]),
    )
    synthetic_feature_parameters = (
        train_feature_parameters[source_indices] + noise * half_width
    )
    return synthetic_feature_parameters
