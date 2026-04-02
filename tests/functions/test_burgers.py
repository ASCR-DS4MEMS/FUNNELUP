import numpy as np
import torch

from gonue.functions.burgers import LinearBurgers_RHS, NonLinearBurgers_RHS


def test_simple_burgers_lin(N=100):

    func = LinearBurgers_RHS()

    function_parameters = np.random.uniform(
        low=0, high=4.0, size=(N, func.n_function_par)
    )
    input_parameters = np.random.uniform(
        low=-20, high=20, size=(N, func.n_input_par)
    )
    w1 = function_parameters[:, func.ind_w1]
    w2 = function_parameters[:, func.ind_w2]
    dudx = input_parameters[:, func.ind_dudx]

    burgers_target = ((w1 + w2) * 0.01) ** 2 * abs(dudx)
    burgers_torch = func.simple_forward(
        torch.from_numpy(function_parameters),
        torch.from_numpy(input_parameters),
    ).numpy()
    assert np.amax(abs(burgers_target - burgers_torch)) < 1e-12

    w1 = np.random.uniform(low=0, high=4, size=N)
    w2 = np.random.uniform(low=0, high=4, size=N)
    dudx = np.random.uniform(low=-20, high=20, size=N)
    burgers_target = ((w1 + w2) * 0.01) ** 2 * abs(dudx)
    assert np.amax(abs(burgers_target - burgers_torch)) > 1e-12


def test_simple_burgers_nl(N=100):

    func = NonLinearBurgers_RHS()

    function_parameters = np.random.uniform(
        low=0, high=4.0, size=(N, func.n_function_par)
    )
    input_parameters = np.random.uniform(
        low=-20, high=20, size=(N, func.n_input_par)
    )
    w1 = function_parameters[:, func.ind_w1]
    w2 = function_parameters[:, func.ind_w2]
    dudx = input_parameters[:, func.ind_dudx]

    burgers_target = ((w1 * w2) * 0.01) ** 2 * abs(dudx)
    burgers_torch = func.simple_forward(
        torch.from_numpy(function_parameters),
        torch.from_numpy(input_parameters),
    ).numpy()
    assert np.amax(abs(burgers_target - burgers_torch)) < 1e-12

    w1 = np.random.uniform(low=0, high=4.0, size=N)
    w2 = np.random.uniform(low=0, high=4.0, size=N)
    dudx = np.random.uniform(low=-20, high=20, size=N)
    burgers_target = ((w1 * w2) * 0.01) ** 2 * abs(dudx)
    assert np.amax(abs(burgers_target - burgers_torch)) > 1e-12


def test_batch_burgers_lin():
    """
    Needs to return a N x M matrix
    N being the number of function parameters
    M being the number of input parameters
    """

    func = LinearBurgers_RHS()

    M = 10
    N = 20

    function_parameters = torch.from_numpy(
        np.random.uniform(low=0, high=4.0, size=(N, func.n_function_par))
    )
    input_parameters = torch.from_numpy(
        np.random.uniform(low=-20, high=20, size=(M, func.n_input_par))
    )
    output = func.forward(function_parameters, input_parameters)

    assert output.shape == (N, M)

    output1 = func.simple_forward(
        function_parameters[0, :][None, :].repeat([M, 1]), input_parameters
    )
    output2 = func.simple_forward(
        function_parameters[1, :][None, :].repeat([M, 1]), input_parameters
    )

    assert torch.allclose(output[0, :], output1, atol=1e-12)
    assert torch.allclose(output[1, :], output2, atol=1e-12)


def test_batch_burgers_nl():
    """
    Needs to return a N x M matrix
    N being the number of function parameters
    M being the number of input parameters
    """

    func = NonLinearBurgers_RHS()

    M = 10
    N = 20

    function_parameters = torch.from_numpy(
        np.random.uniform(low=0, high=0.25, size=(N, func.n_function_par))
    )
    input_parameters = torch.from_numpy(
        np.random.uniform(low=-20, high=20, size=(M, func.n_input_par))
    )
    output = func.forward(function_parameters, input_parameters)

    assert output.shape == (N, M)

    output1 = func.simple_forward(
        function_parameters[0, :][None, :].repeat([M, 1]), input_parameters
    )
    output2 = func.simple_forward(
        function_parameters[1, :][None, :].repeat([M, 1]), input_parameters
    )

    assert torch.allclose(output[0, :], output1, atol=1e-12)
    assert torch.allclose(output[1, :], output2, atol=1e-12)
