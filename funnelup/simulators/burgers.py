from abc import ABC, abstractmethod

import numpy as np
from prettyPlot.plotting import *
from scipy.optimize import root

from funnelup import logger


class Base_Burgers_Simulator(ABC):
    def __init__(self):
        super().__init__()
        self.nu = 0.01
        self.nx = 101
        self.L = 1.0
        self.u_left = 1.0
        self.u_right = -1.0
        self.u_ini = np.linspace(self.u_left, self.u_right, self.nx)

    @abstractmethod
    def _compute_Cs(self, w1: float = 0.0, w2: float = 0.0):
        pass

    def compute_residual(
        self,
        u: np.ndarray,
        nu: float,
        w1: float,
        w2: float,
        dx: float,
        u_left: float,
        u_right: float,
    ) -> np.ndarray:
        R = np.zeros_like(u)
        Cs = self._compute_Cs(w1=w1, w2=w2)

        # Convective term at cell centers: u * du/dx
        conv = u[1:-1] * (u[2:] - u[:-2]) / (2 * dx)

        # Diffusive term: requires computing fluxes at cell faces (i + 1/2)
        du_dx_face = (u[1:] - u[:-1]) / dx

        # Smagorinsky turbulent viscosity at the faces
        nu_t_face = (Cs * dx) ** 2 * np.abs(du_dx_face)
        nu_eff_face = nu + nu_t_face
        diff_flux = nu_eff_face * du_dx_face
        diff = (diff_flux[1:] - diff_flux[:-1]) / dx

        # Residual: conv - diff = 0
        R[1:-1] = conv - diff

        # Dirichlet Boundary Conditions
        R[0] = u[0] - self.u_left
        R[-1] = u[-1] - self.u_right

        return R

    def simulate(self, w1: float = 0.0, w2: float = 0.0):
        # Residual
        dx = self.L / (self.nx - 1)
        x = np.linspace(0, self.L, self.nx)
        u_guess = np.linspace(self.u_left, self.u_right, self.nx)

        start_nu = 0.5
        nu_path = np.geomspace(start_nu, self.nu, num=10)
        for step_nu in nu_path:
            sol = root(
                self.compute_residual,
                u_guess,
                args=(step_nu, w1, w2, dx, self.u_left, self.u_right),
                method="hybr",
            )

            if not sol.success:
                raise RuntimeError(
                    f"Continuation failed at nu={step_nu}: {sol.message}"
                )

            # Update the guess for the next, harder iteration
            u_guess = sol.x

        if not sol.success:
            raise RuntimeError(
                f"Solver failed for w1={w1} w2={w2}: {sol.message}"
            )

        return x, sol.x

    def compute_feature_parameters(self, u: np.ndarray) -> np.ndarray:
        """Features of a solution: du/dx at the cell faces, shape (nx - 1,).

        Parameters
        ----------
        u : np.ndarray
            Solution, shape (nx,).

        Returns
        -------
        feature_parameters : np.ndarray
            du/dx at the cell faces, shape (nx - 1,).
        """
        dx = self.L / (self.nx - 1)
        feature_parameters = (u[1:] - u[:-1]) / dx
        return feature_parameters

    def _compute_qoi_from_sol(self, x, u) -> float:
        """
        Compute the spatial coordinate (x) of the shock.
        Compute the slope of the shock
        """

        # Shock location
        sign_changes = np.where(np.diff(np.sign(u)))[0]

        if len(sign_changes) == 0:
            raise ValueError(
                "No zero-crossing found in the burgers velocity profile."
            )
        if len(sign_changes) > 1:
            logger.warning("Multiple zero crossing where found")

        idx = sign_changes[0]
        x_left, x_right = x[idx], x[idx + 1]
        u_left, u_right = u[idx], u[idx + 1]
        x_shock = x_left - u_left * (x_right - x_left) / (u_right - u_left)

        # Compute the spatial gradient (du/dx)
        du_dx = np.gradient(u, x)
        max_slope = abs(du_dx).max()

        u_25 = np.interp(0.25, x, u)

        return [x_shock, max_slope, u_25]

    def compute_qoi(self, w1: float = 0.0, w2: float = 0.0) -> float:
        """
        Compute the spatial coordinate (x) of the shock.
        Compute the slope of the shock
        """
        x, u = self.simulate(w1=w1, w2=w2)
        return self._compute_qoi_from_sol(x, u)

    def plot_sol(self, x, u, linewidth=3):
        plt.figure(figsize=(8, 5))
        plt.plot(x, u, linewidth=linewidth, color="k")
        pretty_labels("x", "u", fontsize=16, fontname="Times", grid=False)
        plt.tight_layout()
        plt.show()

    def plot_many_sol(self):
        qoi1 = []
        qoi2 = []
        fig = plt.figure()
        for i in range(100):
            w1 = np.random.uniform(0, 4)
            w2 = np.random.uniform(0, 4)
            x, u = self.simulate(w1=w1, w2=w2)
            q = self._compute_qoi_from_sol(x, u)
            qoi1.append(q[0])
            qoi2.append(q[1])
            plt.plot(x, u, linewidth=1, color="k")
        pretty_labels("x", "u", fontsize=16, fontname="Times", grid=False)
        fig = plt.figure()
        plt.hist(qoi1)
        fig = plt.figure()
        plt.hist(qoi2)
        plt.show()


class Linear_Burgers_Simulator(Base_Burgers_Simulator):
    def __init__(self):
        logger.info("Creating Linear Burgers simulator")
        super().__init__()

    def _compute_Cs(self, w1: float = 0.0, w2: float = 0.0):
        return w1 + w2


class NonLinear_Burgers_Simulator(Base_Burgers_Simulator):
    def __init__(self):
        logger.info("Creating Non Linear Burgers simulator")
        super().__init__()

    def _compute_Cs(self, w1: float = 0.0, w2: float = 0.0):
        return w1 * w2


if __name__ == "__main__":
    sim = Linear_Burgers_Simulator()
    sim.plot_many_sol()

    sim = NonLinear_Burgers_Simulator()
    sim.plot_many_sol()
    # sim = Linear_Burgers_Simulator()
    # x, u = sim.simulate(w1=0.1, w2=0.1)
    # sim.plot_sol(x,u)
