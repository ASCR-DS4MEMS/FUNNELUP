from abc import ABC, abstractmethod

import matplotlib.pyplot as plt
import numpy as np
from sksundae.cvode import CVODE

from funnelup import logger


class Base_L63_Simulator(ABC):
    def __init__(self, tmax: float = 10.0):
        super().__init__()
        self.init = [1, 1, 1]
        self.tmin = 0
        self.tmax = tmax

    @abstractmethod
    def _create_solver(self, w1: float = 0.0, w2: float = 0.0):
        pass

    def simulate(self, w1: float = 0.0, w2: float = 0.0, n_points: int = 200):
        solver = self._create_solver(w1=w1, w2=w2)
        soln = solver.solve([self.tmin, self.tmax], self.init)
        if not soln.success:
            raise RuntimeError(
                f"CVODE failed for w1={w1} w2={w2}: {soln.message}"
            )
        t_interp = np.linspace(soln.t.min(), soln.t.max(), n_points)
        y = np.zeros((n_points, 3))
        for i in range(3):
            y[:, i] = np.interp(t_interp, soln.t, soln.y[:, i])
        return y

    def compute_feature_parameters(self, states: np.ndarray) -> np.ndarray:
        """Features of a trajectory: the y component, input of the closure.

        Parameters
        ----------
        states : np.ndarray
            Trajectory (x, y, z), shape (n_points, 3).

        Returns
        -------
        feature_parameters : np.ndarray
            y at each time, shape (n_points,).
        """
        feature_parameters = states[:, 1]
        return feature_parameters

    def compute_qoi(self, w1=0, w2=0):
        y_int = self.simulate(w1=w1, w2=w2, n_points=1000)
        qoi = [y_int[-1:, 0], y_int[-1:, 1], y_int[-1:, 2]]
        return qoi

    def plot_sol(self, y):
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        if not isinstance(y, list):
            y = [y]
        for ysol in y:
            ax.plot(ysol[:, 0], ysol[:, 1], ysol[:, 2], lw=0.6)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        plt.tight_layout()
        plt.show()


class Linear_L63_Simulator(Base_L63_Simulator):
    def __init__(self, tmax: float = 10.0):
        logger.info("Creating Linear L63 simulator")
        super().__init__(tmax=tmax)

    def _create_solver(self, w1: float = 0.0, w2: float = 0.0):
        def rhsfn_clos(t, y, yp):
            yp[0] = 10 * (y[1] - y[0])
            yp[1] = y[0] * (28 - y[2]) - y[1] + (w1 + w2) * y[1]
            yp[2] = y[0] * y[1] - (8 / 3) * y[2]

        solver = CVODE(rhsfn_clos)
        return solver


class NonLinear_L63_Simulator(Base_L63_Simulator):
    def __init__(self, tmax: float = 10.0):
        logger.info("Creating Non linear L63 simulator")
        super().__init__(tmax=tmax)

    def _create_solver(self, w1: float = 0.0, w2: float = 0.0):
        def rhsfn_clos(t, y, yp):
            yp[0] = 10 * (y[1] - y[0])
            yp[1] = y[0] * (28 - y[2]) - y[1] + (w1 * w2) * y[1]
            yp[2] = y[0] * y[1] - (8 / 3) * y[2]

        solver = CVODE(rhsfn_clos)
        return solver


if __name__ == "__main__":
    sim = NonLinear_L63_Simulator()
    y = sim.simulate(w1=0, w2=0)
    sim.plot_sol(y)
