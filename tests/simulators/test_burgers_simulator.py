import numpy as np

from funnelup.simulators.burgers import Linear_Burgers_Simulator


def test_compute_feature_parameters():
    simulator = Linear_Burgers_Simulator()
    x = np.linspace(0.0, simulator.L, simulator.nx)
    # u = 1 - 2x has du/dx = -2 at every face
    feature_parameters = simulator.compute_feature_parameters(1.0 - 2.0 * x)
    assert feature_parameters.shape == (simulator.nx - 1,)
    assert np.allclose(feature_parameters, -2.0)

    # a jump of 1 between nodes 2 and 3 is a face slope of 1 / dx there
    u = np.zeros(simulator.nx)
    u[3:] = 1.0
    feature_parameters = simulator.compute_feature_parameters(u)
    dx = simulator.L / (simulator.nx - 1)
    assert np.isclose(feature_parameters[2], 1.0 / dx)
    assert np.count_nonzero(feature_parameters) == 1
