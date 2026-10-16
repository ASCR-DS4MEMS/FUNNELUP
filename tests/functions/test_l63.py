import numpy as np
import torch

from funnelup.functions.lorenz63 import (
    LinearLorenz63_RHS,
    NonLinearLorenz63_RHS,
)


def test_simple_l63_lin(N=100):

    func = LinearLorenz63_RHS()

    stochastic_parameters = np.random.uniform(
        low=0, high=0.25, size=(N, func.n_stochastic_par)
    )
    feature_parameters = np.random.uniform(
        low=-20, high=20, size=(N, func.n_feature_par)
    )
    w1 = stochastic_parameters[:, func.ind_w1]
    w2 = stochastic_parameters[:, func.ind_w2]
    y = feature_parameters[:, func.ind_y]

    l63_target = (w1 + w2) * y
    l63_torch = func.simple_forward(
        torch.from_numpy(stochastic_parameters),
        torch.from_numpy(feature_parameters),
    ).numpy()
    assert np.amax(abs(l63_target - l63_torch)) < 1e-12

    w1 = np.random.uniform(low=0, high=0.25, size=N)
    w2 = np.random.uniform(low=0, high=0.25, size=N)
    y = np.random.uniform(low=-20, high=20, size=N)
    l63_target = (w1 + w2) * y
    assert np.amax(abs(l63_target - l63_torch)) > 1e-12


def test_simple_l63_nl(N=100):

    func = NonLinearLorenz63_RHS()

    stochastic_parameters = np.random.uniform(
        low=0, high=0.25, size=(N, func.n_stochastic_par)
    )
    feature_parameters = np.random.uniform(
        low=-20, high=20, size=(N, func.n_feature_par)
    )
    w1 = stochastic_parameters[:, func.ind_w1]
    w2 = stochastic_parameters[:, func.ind_w2]
    y = feature_parameters[:, func.ind_y]

    l63_target = (w1 * w2) * y
    l63_torch = func.simple_forward(
        torch.from_numpy(stochastic_parameters),
        torch.from_numpy(feature_parameters),
    ).numpy()
    assert np.amax(abs(l63_target - l63_torch)) < 1e-12

    w1 = np.random.uniform(low=0, high=0.25, size=N)
    w2 = np.random.uniform(low=0, high=0.25, size=N)
    y = np.random.uniform(low=-20, high=20, size=N)
    l63_target = (w1 * w2) * y
    assert np.amax(abs(l63_target - l63_torch)) > 1e-12


def test_batch_l63_lin():
    """
    Needs to return a N x M matrix
    N being the number of function parameters
    M being the number of input parameters
    """

    func = LinearLorenz63_RHS()

    M = 10
    N = 20

    stochastic_parameters = torch.from_numpy(
        np.random.uniform(low=0, high=0.25, size=(N, func.n_stochastic_par))
    )
    feature_parameters = torch.from_numpy(
        np.random.uniform(low=-20, high=20, size=(M, func.n_feature_par))
    )
    output = func.forward(stochastic_parameters, feature_parameters)

    assert output.shape == (N, M)

    output1 = func.simple_forward(
        stochastic_parameters[0, :][None, :].repeat([M, 1]), feature_parameters
    )
    output2 = func.simple_forward(
        stochastic_parameters[1, :][None, :].repeat([M, 1]), feature_parameters
    )

    assert torch.allclose(output[0, :], output1, atol=1e-12)
    assert torch.allclose(output[1, :], output2, atol=1e-12)


def test_batch_l63_nl():
    """
    Needs to return a N x M matrix
    N being the number of function parameters
    M being the number of input parameters
    """

    func = NonLinearLorenz63_RHS()

    M = 10
    N = 20

    stochastic_parameters = torch.from_numpy(
        np.random.uniform(low=0, high=0.25, size=(N, func.n_stochastic_par))
    )
    feature_parameters = torch.from_numpy(
        np.random.uniform(low=-20, high=20, size=(M, func.n_feature_par))
    )
    output = func.forward(stochastic_parameters, feature_parameters)

    assert output.shape == (N, M)

    output1 = func.simple_forward(
        stochastic_parameters[0, :][None, :].repeat([M, 1]), feature_parameters
    )
    output2 = func.simple_forward(
        stochastic_parameters[1, :][None, :].repeat([M, 1]), feature_parameters
    )

    assert torch.allclose(output[0, :], output1, atol=1e-12)
    assert torch.allclose(output[1, :], output2, atol=1e-12)


if __name__ == "__main__":
    test_simple_l63_lin()
    test_batch_l63_lin()
    test_simple_l63_nl()
    test_batch_l63_nl()
