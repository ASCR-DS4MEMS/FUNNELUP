import torch

from gonue import logger


class SpalartAllmaras_RHS(torch.nn.Module):
    def __init__(self, Re_tau_round=5200):
        logger.info("Creating SA RHS function")
        super(SpalartAllmaras_RHS, self).__init__()
        # Needed for nu
        self.Re_tau_table = {
            180: 182.088,
            550: 543.496,
            1000: 1000.512,
            2000: 1994.756,
            5200: 5185.897,
        }
        self.Re_tau = self.Re_tau_table[Re_tau_round]

        self.kappa = 0.41
        self.nu = 1.0 / self.Re_tau

        # Function Parameter order
        # 0: sigmav
        # 1: cb1
        # 2: cb2
        # 3: cw2
        # 4: cw3

        # Input Parameters order
        # 0: U
        # 1: dyU
        # 2: nu_tilde
        # 3: y
        # 4: dynu
        # 5: dyynu

    def get_cw1(
        self, sigmav: torch.Tensor, cb1: torch.Tensor, cb2: torch.Tensor
    ) -> torch.Tensor:
        return cb1 / self.kappa**2 + (1.0 + cb2) / sigmav

    def get_nuT(self, nu_tilde: torch.Tensor) -> torch.Tensor:
        temp = (nu_tilde / self.nu) ** 3
        return nu_tilde * (temp / (temp + 7.1**3))

    def get_Pnu(
        self,
        cb1: torch.Tensor,
        dyU: torch.Tensor,
        nu_tilde: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        nuT = self.get_nuT(nu_tilde)
        S_tilde = (
            dyU
            + (-(nu_tilde**2) / (self.nu + nuT) + nu_tilde)
            / (self.kappa * y) ** 2
        )
        return cb1 * S_tilde * nu_tilde

    def get_Enu(
        self,
        sigmav: torch.Tensor,
        cb1: torch.Tensor,
        cb2: torch.Tensor,
        cw2: torch.Tensor,
        cw3: torch.Tensor,
        dyU: torch.Tensor,
        nu_tilde: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        nuT = self.get_nuT(nu_tilde)
        S_tilde = (
            dyU
            + (-(nu_tilde**2) / (self.nu + nuT) + nu_tilde)
            / (self.kappa * y) ** 2
        )
        r = torch.sign(y) * nu_tilde / (S_tilde * (self.kappa * y) ** 2)
        g = r + cw2 * (r**6 - r)
        f = g * ((1.0 + cw3**6) / (cw3**6 + g**6)) ** (1.0 / 6.0)
        cw1 = self.get_cw1(sigmav=sigmav, cb1=cb1, cb2=cb2)
        Enu = torch.sign(y) * cw1 * (nu_tilde / y) ** 2 * f
        return Enu

    def get_dnudt(
        self,
        sigmav: torch.Tensor,
        cb1: torch.Tensor,
        cb2: torch.Tensor,
        cw2: torch.Tensor,
        cw3: torch.Tensor,
        U: torch.Tensor,
        dyU: torch.Tensor,
        nu_tilde: torch.Tensor,
        dynu: torch.Tensor,
        dyynu: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.get_Pnu(cb1=cb1, dyU=dyU, nu_tilde=nu_tilde, y=y)
            - self.get_Enu(
                sigmav=sigmav,
                cb1=cb1,
                cb2=cb2,
                cw2=cw2,
                cw3=cw3,
                dyU=dyU,
                nu_tilde=nu_tilde,
                y=y,
            )
            + 1.0
            / sigmav
            * ((self.nu + nu_tilde) * dyynu + (1.0 + cb2) * dynu**2)
        )

    def simple_forward(
        self, input_parameters: torch.Tensor, function_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Function parameters is (N, 5)
        Input parameters is (N, 6)
        Returns (N,)
        """
        U = input_parameters[:, 0]
        dyU = input_parameters[:, 1]
        nu_tilde = input_parameters[:, 2]
        y = input_parameters[:, 3]
        dynu = input_parameters[:, 4]
        dyynu = input_parameters[:, 5]

        sigmav = function_parameters[:, 0]
        cb1 = function_parameters[:, 1]
        cb2 = function_parameters[:, 2]
        cw2 = function_parameters[:, 3]
        cw3 = function_parameters[:, 4]

        dnudt = self.get_dnudt(
            sigmav=sigmav,
            cb1=cb1,
            cb2=cb2,
            cw2=cw2,
            cw3=cw3,
            U=U,
            dyU=dyU,
            nu_tilde=nu_tilde,
            dynu=dynu,
            dyynu=dyynu,
            y=y,
        )
        return dnudt

    def forward(
        self, input_parameters: torch.Tensor, function_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Function parameters is (N, 5)
        Input parameters is (M, 6)
        Returns (N,M)
        """
        U = input_parameters[None, :, 0]
        dyU = input_parameters[None, :, 1]
        nu_tilde = input_parameters[None, :, 2]
        y = input_parameters[None, :, 3]
        dynu = input_parameters[None, :, 4]
        dyynu = input_parameters[None, :, 5]

        sigmav = function_parameters[:, None, 0]
        cb1 = function_parameters[:, None, 1]
        cb2 = function_parameters[:, None, 2]
        cw2 = function_parameters[:, None, 3]
        cw3 = function_parameters[:, None, 4]

        dnudt = self.get_dnudt(
            sigmav=sigmav,
            cb1=cb1,
            cb2=cb2,
            cw2=cw2,
            cw3=cw3,
            U=U,
            dyU=dyU,
            nu_tilde=nu_tilde,
            dynu=dynu,
            dyynu=dyynu,
            y=y,
        )
        return dnudt

    # def forward(
    #    self,
    #    functional_parameters: torch.Tensor,
    #    input_parameters: torch.Tensor,
    # ) -> torch.Tensor:
    #    """
    #    functional_parameters should be of shape (N, d)
    #    input_parameters should be of shape (M,)
    #    """

    #    assert len(functional_parameters.shape) == 2
    #    assert len(input_parameters.shape) == 2
    #    assert input_parameters.shape[1] == 1

    #    coeffs = functional_parameters[:, None, :]  # becomes (N, 1, d1)
    #    x = input_parameters[None, :, 0]  # becomes (1, M)

    #    # Vectorized polynomial evaluation
    #    y = torch_polyval(coeffs, x)

    #    return y
