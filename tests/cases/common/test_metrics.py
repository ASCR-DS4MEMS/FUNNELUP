import numpy as np
import pytest
from scipy.stats import wasserstein_distance

from cases.common.metrics import (
    coverage,
    loss_L,
    loss_Linf,
    moment_errors,
    w1_per_qoi,
)


def test_loss_L():
    chi_full = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    chi_embedded = np.array([[1.0, 0.0, 3.0], [1.0, 1.0, 1.0]])
    # squared errors: [0, 4, 0], [1, 1, 1] -> mean 7 / 6
    assert np.isclose(loss_L(chi_full, chi_embedded), 7.0 / 6.0)
    assert loss_L(chi_full, chi_full) == 0.0


def test_loss_Linf():
    chi_full = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    chi_embedded = np.array([[1.0, 0.0, 3.0], [1.0, 1.0, 1.0]])
    # max squared error per xi: 4 and 1 -> mean 2.5
    assert np.isclose(loss_Linf(chi_full, chi_embedded), 2.5)
    assert loss_Linf(chi_full, chi_embedded) > loss_L(chi_full, chi_embedded)

    # error constant across features: L_inf equals L
    rng = np.random.default_rng(0)
    chi_full = rng.normal(size=(5, 4))
    offsets = rng.normal(size=(5, 1))
    chi_embedded = chi_full + offsets
    assert np.isclose(
        loss_Linf(chi_full, chi_embedded), loss_L(chi_full, chi_embedded)
    )


def test_coverage():
    features_train = np.array([[0.0, -1.0], [1.0, 1.0], [0.5, 0.0]])

    features_visited = np.array([[0.2, 0.5], [0.9, -0.9]])
    result = coverage(features_visited, features_train)
    assert result["fraction_outside"] == 0.0
    assert np.array_equal(result["train_min"], np.array([0.0, -1.0]))
    assert np.array_equal(result["train_max"], np.array([1.0, 1.0]))
    assert np.array_equal(result["visited_min"], np.array([0.2, -0.9]))
    assert np.array_equal(result["visited_max"], np.array([0.9, 0.5]))

    # one point above in feature 0, one below in feature 1, two inside
    features_visited = np.array(
        [[1.5, 0.0], [0.5, -2.0], [0.5, 0.5], [1.0, -1.0]]
    )
    result = coverage(features_visited, features_train)
    assert result["fraction_outside"] == 0.5


def test_w1_per_qoi():
    rng = np.random.default_rng(0)
    qoi_a = rng.normal(size=(200, 3))
    qoi_b = rng.normal(loc=1.0, size=(150, 3))
    w1 = w1_per_qoi(qoi_a, qoi_b)
    assert w1.shape == (3,)
    for i_qoi in range(3):
        expected = wasserstein_distance(qoi_a[:, i_qoi], qoi_b[:, i_qoi])
        assert w1[i_qoi] == expected

    assert np.all(w1_per_qoi(qoi_a, qoi_a) == 0.0)

    shift = np.array([0.5, 1.0, 2.0])
    w1 = w1_per_qoi(qoi_a, qoi_a + shift[None, :])
    assert np.allclose(w1, shift)


def test_moment_errors():
    # reference: mean [1, 10], std [1, 2] (population std)
    qoi_reference = np.array([[0.0, 8.0], [2.0, 12.0]])
    # compared: mean [2, 10], std [2, 1]
    qoi_compared = np.array([[0.0, 9.0], [4.0, 11.0]])
    errors = moment_errors(qoi_reference, qoi_compared)
    assert np.allclose(errors["mean_error"], [1.0, 0.0])
    assert np.allclose(errors["relative_mean_error"], [1.0, 0.0])
    assert np.allclose(errors["std_error"], [1.0, 0.5])

    # relative to a negative mean: |(-4) - (-2)| / |-4| = 0.5
    errors = moment_errors(
        np.array([[-5.0], [-3.0]]), np.array([[-3.0], [-1.0]])
    )
    assert np.allclose(errors["relative_mean_error"], [0.5])

    errors = moment_errors(qoi_reference, qoi_reference)
    assert np.all(errors["mean_error"] == 0.0)
    assert np.all(errors["std_error"] == 0.0)

    # point mass (collapsed input): std error is 1
    point_mass = np.array([[1.0, 10.0]])
    errors = moment_errors(qoi_reference, point_mass)
    assert np.allclose(errors["std_error"], [1.0, 1.0])
    assert np.allclose(errors["mean_error"], [0.0, 0.0])

    # a reference QoI without spread cannot normalize the errors
    with pytest.raises(AssertionError):
        moment_errors(np.ones((3, 1)), np.ones((3, 1)))
    # nor can a reference QoI with zero mean
    with pytest.raises(AssertionError):
        moment_errors(np.array([[-1.0], [1.0]]), np.ones((3, 1)))
