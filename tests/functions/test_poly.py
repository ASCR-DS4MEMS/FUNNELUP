import numpy as np
import torch

from funnelup.functions.polynomial import Poly_RHS


def test_simple_polyval():

    polyfunc = Poly_RHS()

    coeff = np.random.uniform(low=-10, high=10, size=10)
    x = np.random.uniform(low=-10, high=10, size=100)
    poly_target = np.polyval(coeff, x)
    poly_torch = polyfunc.simple_forward(
        torch.from_numpy(coeff), torch.from_numpy(x)
    ).numpy()
    assert np.amax(abs(poly_target - poly_torch)) < 1e-12
    coeff2 = np.random.uniform(low=-10, high=10, size=10)
    poly_target2 = np.polyval(coeff2, x)
    assert np.amax(abs(poly_target2 - poly_torch)) > 1e-12


def test_batch_polyval():
    """
    Needs to return a N x M matrix
    N being the number of function parameters
    M being the number of input parameters
    """

    d = 10
    M = 20

    polyfunc = Poly_RHS()

    coeff1 = np.random.uniform(low=-10, high=10, size=d)
    coeff2 = np.random.uniform(low=-10, high=10, size=d)
    x = np.random.uniform(low=-10, high=10, size=M)

    poly_target1 = np.polyval(coeff1, x)
    poly_target2 = np.polyval(coeff2, x)

    # N=2
    coeff_stack = np.vstack((coeff1, coeff2))
    # M=100
    poly_torch = polyfunc.forward(
        torch.from_numpy(coeff_stack), torch.from_numpy(x.reshape(-1, 1))
    ).numpy()

    assert poly_torch.shape == (2, M)

    assert np.amax(abs(poly_target1 - poly_torch[0, :])) < 1e-12
    assert np.amax(abs(poly_target2 - poly_torch[1, :])) < 1e-12
    assert np.amax(abs(poly_target2 - poly_torch[0, :])) > 1e-12
    assert np.amax(abs(poly_target1 - poly_torch[1, :])) > 1e-12


if __name__ == "__main__":
    test_simple_polyval()
    test_batch_polyval()
