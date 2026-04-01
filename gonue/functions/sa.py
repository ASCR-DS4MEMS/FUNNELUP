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

    def get_dUdt(
        self,
        dyU: torch.Tensor,
        dyyU: torch.Tensor,
        nu_tilde: torch.Tensor,
        dynuT: torch.Tensor,
    ) -> torch.Tensor:
        nuT = self.get_nuT(nu_tilde)
        dUdt = 1.0 + (self.nu + nuT) * dyyU + dynuT * dyU
        return dUdt

    def get_Pnu_unstable(
        self,
        cb1: torch.Tensor,
        dyU: torch.Tensor,
        nu_tilde: torch.Tensor,
        y: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:

        nuT = self.get_nuT(nu_tilde)
        # Mask for y > 0 to avoid division by zero
        mask = y > eps
        S_tilde = torch.zeros_like(dyU)
        S_tilde[mask] = (
            dyU[mask]
            + (-(nu_tilde[mask] ** 2) / (self.nu + nuT[mask]) + nu_tilde[mask])
            / (self.kappa * y[mask]) ** 2
        )
        Pnu = cb1 * S_tilde * nu_tilde
        return Pnu

    def get_Pnu(
        self,
        cb1: torch.Tensor,
        dyU: torch.Tensor,
        nu_tilde: torch.Tensor,
        y: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        nuT = self.get_nuT(nu_tilde)
        S_tilde = self.get_S_tilde(
            cb1=cb1, dyU=dyU, nu_tilde=nu_tilde, y=y, eps=eps
        )
        Pnu = cb1 * S_tilde * nu_tilde
        return Pnu

    def get_S_tilde(
        self,
        cb1: torch.Tensor,
        dyU: torch.Tensor,
        nu_tilde: torch.Tensor,
        y: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:

        nuT = self.get_nuT(nu_tilde)
        # Safe S tilde, avoid divisions by 0
        denom_ky = (self.kappa * y) ** 2
        denom_ky = torch.clamp(denom_ky, min=eps)
        denom_nu = torch.clamp(self.nu + nuT, min=eps)
        term = -(nu_tilde * nu_tilde) / denom_nu + nu_tilde
        S_tilde = dyU + term / denom_ky
        S_tilde = torch.where(
            S_tilde.abs() < eps, torch.full_like(S_tilde, eps), S_tilde
        )
        return S_tilde

    def get_Enu_unstable(
        self,
        sigmav: torch.Tensor,
        cb1: torch.Tensor,
        cb2: torch.Tensor,
        cw2: torch.Tensor,
        cw3: torch.Tensor,
        dyU: torch.Tensor,
        nu_tilde: torch.Tensor,
        y: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:

        nuT = self.get_nuT(nu_tilde)
        # Mask for y > 0 to avoid division by zero
        mask = y > eps

        S_tilde = torch.zeros_like(dyU)
        S_tilde[mask] = (
            dyU[mask]
            + (-(nu_tilde[mask] ** 2) / (self.nu + nuT[mask]) + nu_tilde[mask])
            / (self.kappa * y[mask]) ** 2
        )

        r = torch.zeros_like(y)
        r[mask] = nu_tilde[mask] / (
            S_tilde[mask] * (self.kappa * y[mask]) ** 2
        )

        g = r + cw2 * (r**6 - r)
        f = g * ((1.0 + cw3**6) / (cw3**6 + g**6)) ** (1.0 / 6.0)
        cw1 = self.get_cw1(sigmav=sigmav, cb1=cb1, cb2=cb2)

        Enu = torch.zeros_like(y)
        Enu[mask] = cw1 * (nu_tilde[mask] / y[mask]) ** 2 * f[mask]
        return Enu

    def get_dnudt_unstable(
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
            self.get_Pnu_unstable(cb1=cb1, dyU=dyU, nu_tilde=nu_tilde, y=y)
            - self.get_Enu_unstable(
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
        eps: float = 1e-8,
    ) -> torch.Tensor:

        def safe_pow_frac(x, power, eps=eps):
            # Make sure x is positive
            x = torch.clamp(x, min=eps, max=1e12)
            return torch.exp(torch.log(x) * power)

        def pow6_stable(x, eps=eps):
            # Make sure we don't divide stuff by 0
            return (x * x + eps).pow(3)

        nuT = self.get_nuT(nu_tilde)
        cw1 = self.get_cw1(sigmav=sigmav, cb1=cb1, cb2=cb2)

        # Safe S tilde, avoid divisions by 0
        denom_ky = (self.kappa * y) ** 2
        denom_ky = torch.clamp(denom_ky, min=eps)
        denom_nu = torch.clamp(self.nu + nuT, min=eps)
        term = -(nu_tilde * nu_tilde) / denom_nu + nu_tilde
        S_tilde = dyU + term / denom_ky
        S_tilde = torch.where(
            S_tilde.abs() < eps, torch.full_like(S_tilde, eps), S_tilde
        )

        # R compute
        r = torch.sign(y) * nu_tilde / (S_tilde * denom_ky)
        r = torch.clamp(r, min=-1e6, max=1e6)

        # Compute g
        r6 = pow6_stable(r)
        g = r + cw2 * (r6 - r)
        g = torch.clamp(g, min=-1e6, max=1e6)

        # Compute f = g * ((1 + c^6)/(c^6 + g^6))^(1/6)
        c6 = pow6_stable(cw3)
        g6 = pow6_stable(g)
        numerator = 1.0 + c6
        denominator = c6 + g6 + eps
        ratio = numerator / denominator
        f = g * safe_pow_frac(ratio, 1.0 / 6.0)

        #  (nu_tilde / y) ** 2
        y_safe = torch.clamp(y, min=eps)
        nt_y_sq = (nu_tilde / y_safe) ** 2

        Enu = torch.sign(y) * cw1 * nt_y_sq * f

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
        eps: float = 1e-8,
    ) -> torch.Tensor:
        return (
            self.get_Pnu(cb1=cb1, dyU=dyU, nu_tilde=nu_tilde, y=y, eps=eps)
            - self.get_Enu(
                sigmav=sigmav,
                cb1=cb1,
                cb2=cb2,
                cw2=cw2,
                cw3=cw3,
                dyU=dyU,
                nu_tilde=nu_tilde,
                y=y,
                eps=eps,
            )
            + 1.0
            / torch.where(
                sigmav.abs() < eps, torch.full_like(sigmav, eps), sigmav
            )
            * ((self.nu + nu_tilde) * dyynu + (1.0 + cb2) * dynu**2)
        )

    def simple_forward(
        self, function_parameters: torch.Tensor, input_parameters: torch.Tensor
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
        self, function_parameters: torch.Tensor, input_parameters: torch.Tensor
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

        # assert not torch.isnan(dnudt).any()
        return dnudt
