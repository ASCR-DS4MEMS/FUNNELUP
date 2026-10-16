from types import SimpleNamespace

import numpy as np
import pytest

from funnelup.simulators.lorenz63 import Linear_L63_Simulator


class FailingSolver:
    def solve(self, time_span, init):
        return SimpleNamespace(success=False, message="too much work")


class FailingSimulator(Linear_L63_Simulator):
    def _create_solver(self, w1=0.0, w2=0.0):
        return FailingSolver()


def test_simulate():
    # default horizon unchanged (t in [0, 10]); a longer one on request
    assert Linear_L63_Simulator().tmax == 10.0
    simulator = Linear_L63_Simulator(tmax=20.0)
    states = simulator.simulate(w1=0.1, w2=0.1, n_points=401)
    assert states.shape == (401, 3)
    # starts at the initial condition (1, 1, 1)
    assert np.allclose(states[0], [1.0, 1.0, 1.0])
    assert np.all(np.isfinite(states))

    # a failed CVODE solve raises instead of returning a bad trajectory
    with pytest.raises(RuntimeError):
        FailingSimulator().simulate(w1=0.1, w2=0.1)


def test_compute_feature_parameters():
    simulator = Linear_L63_Simulator()
    states = np.arange(12.0).reshape(4, 3)
    # the y component (second column)
    feature_parameters = simulator.compute_feature_parameters(states)
    assert np.array_equal(feature_parameters, [1.0, 4.0, 7.0, 10.0])
