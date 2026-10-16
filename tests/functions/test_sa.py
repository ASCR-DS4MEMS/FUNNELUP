import numpy as np
import torch

from funnelup.functions.sa import SpalartAllmaras_RHS


def test_simple_sa():

    safunc = SpalartAllmaras_RHS(Re_tau_round=5200)

    feature_parameters = torch.from_numpy(
        np.random.uniform(low=-10, high=10, size=(42, 6))
    )
    stochastic_parameters = torch.from_numpy(
        np.random.uniform(low=-10, high=10, size=(42, 5))
    )

    output = safunc.simple_forward(stochastic_parameters, feature_parameters)
    assert output.shape == (42,)


def test_batched_sa():
    """
    Needs to return a N x M matrix
    N being the number of function parameters
    M being the number of input parameters
    """

    safunc = SpalartAllmaras_RHS(Re_tau_round=5200)

    M = 3
    N = 2

    stochastic_parameters = torch.from_numpy(
        np.random.uniform(low=-10, high=10, size=(N, 5))
    )
    feature_parameters = torch.from_numpy(
        np.random.uniform(low=-10, high=10, size=(M, 6))
    )

    output = safunc.forward(stochastic_parameters, feature_parameters)

    assert output.shape == (N, M)

    output1 = safunc.simple_forward(
        stochastic_parameters[0, :][None, :].repeat([M, 1]), feature_parameters
    )
    output2 = safunc.simple_forward(
        stochastic_parameters[1, :][None, :].repeat([M, 1]), feature_parameters
    )

    assert torch.allclose(output[0, :], output1, atol=1e-12)
    assert torch.allclose(output[1, :], output2, atol=1e-12)


if __name__ == "__main__":
    test_simple_sa()
    test_batched_sa()
