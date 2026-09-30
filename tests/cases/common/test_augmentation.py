import numpy as np
import pytest

from cases.common.augmentation import augment_features


def test_augment_features():
    rng = np.random.default_rng(0)
    train_feature_parameters = rng.uniform(-19.0, 0.0, size=(100, 2))
    feature_min = np.amin(train_feature_parameters, axis=0)
    feature_max = np.amax(train_feature_parameters, axis=0)
    half_width = 0.1 * (feature_max - feature_min)

    np.random.seed(1)
    synthetic = augment_features(
        train_feature_parameters, n_synthetic=300, noise_magnitude=0.1
    )
    assert synthetic.shape == (300, 2)
    assert np.all(synthetic >= feature_min - half_width)
    assert np.all(synthetic <= feature_max + half_width)
    # noise actually moves points off the recorded values
    assert not np.all(np.isin(synthetic, train_feature_parameters))

    # same seed -> same output
    np.random.seed(1)
    synthetic_same = augment_features(
        train_feature_parameters, n_synthetic=300, noise_magnitude=0.1
    )
    assert np.array_equal(synthetic, synthetic_same)

    # no noise -> exact copies of recorded points
    copies = augment_features(
        train_feature_parameters, n_synthetic=50, noise_magnitude=0.0
    )
    for point in copies:
        assert np.any(np.all(train_feature_parameters == point, axis=1))

    # no synthetic points
    empty = augment_features(
        train_feature_parameters, n_synthetic=0, noise_magnitude=0.1
    )
    assert empty.shape == (0, 2)

    # a constant feature cannot be perturbed
    constant = np.ones((10, 1))
    with pytest.raises(AssertionError):
        augment_features(constant, n_synthetic=5, noise_magnitude=0.1)
