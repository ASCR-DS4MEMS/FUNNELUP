import torch

from funnelup import logger


class SpalartAllmaras_RHS(torch.nn.Module):
    def __init__(self, Re_tau_round=5200, g_clamp_val: float = 1e6):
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

        # Physics constants
        self.nu = 1.0 / self.Re_tau

        # Parameters held constant
        self.kappa = 0.41
        self.cv1 = 7.1

        self.g_clamp_val = g_clamp_val
        # Stochastic parameter order
        # 0: sigmav
        # 1: cb1
        # 2: cb2
        # 3: cw2
        # 4: cw3

        # Feature parameter order
        # 0: dyU_plus
        # 1: nu_tilde_star
        # 2: y_star
        # 3: dynu_star
        # 4: dyynu_star

    def pow6_stable(self, x: torch.Tensor, eps: float = 1e-8):
        return (x * x + eps).pow(3)

    def pow_frac_stable(
        self, x: torch.Tensor, power: float, eps: float = 1e-8
    ):
        x = torch.clamp(x, min=1e-38, max=1e12)
        return torch.exp(torch.log(x) * power)

    def get_cw1(
        self, sigmav: torch.Tensor, cb1: torch.Tensor, cb2: torch.Tensor
    ) -> torch.Tensor:
        # print(f"cb1 = {cb1}")
        # print(f"kappa = {cb1}")
        # print(f"cb2 = {cb2}")
        # print(f"sigmav = {sigmav}")

        return cb1 / self.kappa**2 + (1.0 + cb2) / sigmav

    def get_nuT_star(self, nu_tilde_star: torch.Tensor) -> torch.Tensor:
        """Compute non-dimensional eddy viscosity nu_t_star from nu_tilde_star.
        nu_t* = nu_tilde* * f_v1
        """
        chi = nu_tilde_star / self.nu
        chi3 = chi**3
        fv1 = chi3 / (chi3 + self.cv1**3)
        return nu_tilde_star * fv1

    def get_dUdt_plus(
        self,
        dyU_plus: torch.Tensor,
        dyyU_plus: torch.Tensor,
        nu_tilde_star: torch.Tensor,
        y_star: torch.Tensor,
        dynuT_star: torch.Tensor,
        nuT_star: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute non-dimensional time derivative of velocity U plus
        d(U+)/dt = 1 + (1/Re_tau + nu_t*) * d^2(U+)/dy*^2 + d(nu_t*)/dy* * dU*/dy*
        """
        res = (
            1.0 + (self.nu + nuT_star) * dyyU_plus + dynuT_star * dyU_plus
        ) * torch.sign(y_star)
        return res

    def get_S_tilde_star(
        self,
        dyU_plus: torch.Tensor,
        nu_tilde_star: torch.Tensor,
        y_star: torch.Tensor,
        nuT_star: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """
        Compute non-dimensional Stilde* from dyU* and nu_tilde*.
        Stilde* = S* + (nu_tilde* / (kappa * y*)^2) * f_v2
        """
        # S* = |dU*/dy*|
        S_star = torch.abs(dyU_plus)

        # Safe S tilde, avoid divisions by 0
        denom_ky = torch.clamp((self.kappa * y_star) ** 2, min=1e-30)
        denom_nu = torch.clamp(self.nu + nuT_star, min=eps)
        fv2 = 1.0 - (nu_tilde_star / denom_nu)
        Stilde_star = S_star + (nu_tilde_star / denom_ky) * fv2
        return Stilde_star

    def get_Pnu_star(
        self,
        cb1: torch.Tensor,
        dyU_plus: torch.Tensor,
        nu_tilde_star: torch.Tensor,
        y_star: torch.Tensor,
        S_tilde_star: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        return cb1 * S_tilde_star * nu_tilde_star

    def get_r(
        self,
        dyU_plus: torch.Tensor,
        nu_tilde_star: torch.Tensor,
        y_star: torch.Tensor,
        S_tilde_star: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """
        Compute the dimensionless parameter r.
        r = nu_tilde* / (S_tilde* * (kappa * y*)^2)
        """
        denom = S_tilde_star * (self.kappa * y_star) ** 2
        denom = torch.sign(denom) * torch.clamp(torch.abs(denom), min=1e-30)

        r = torch.sign(y_star) * nu_tilde_star / denom
        # r = torch.clamp(r, min=-1e6, max=1e6)
        return r

    def get_fw(
        self,
        cw2: torch.Tensor,
        cw3: torch.Tensor,
        dyU_plus: torch.Tensor,
        nu_tilde_star: torch.Tensor,
        y_star: torch.Tensor,
        S_tilde_star: torch.Tensor,
        eps: float = 1e-8,
        g_clamp: bool = True,
    ) -> torch.Tensor:
        r = self.get_r(
            dyU_plus=dyU_plus,
            nu_tilde_star=nu_tilde_star,
            y_star=y_star,
            S_tilde_star=S_tilde_star,
            eps=eps,
        )
        # Compute g
        r6 = self.pow6_stable(r, eps=eps)
        g = r + cw2 * (r6 - r)
        if g_clamp:
            g = torch.clamp(g, min=-self.g_clamp_val, max=self.g_clamp_val)

        # Compute fw = g * ((1 + cw3^6)/(cw3^6 + g^6))^(1/6)
        cw3_6 = self.pow6_stable(cw3, eps=eps)
        g6 = self.pow6_stable(g, eps=eps)
        numerator = 1.0 + cw3_6
        denominator = torch.clamp(cw3_6 + g6, min=eps)
        ratio = numerator / denominator
        fw3 = g * self.pow_frac_stable(ratio, 1.0 / 6.0, eps=eps)

        return fw3

    def get_Dnu_star(
        self,
        cw1: torch.Tensor,
        cw2: torch.Tensor,
        cw3: torch.Tensor,
        dyU_plus: torch.Tensor,
        nu_tilde_star: torch.Tensor,
        y_star: torch.Tensor,
        S_tilde_star: torch.Tensor,
        eps: float = 1e-8,
        g_clamp: bool = True,
    ) -> torch.Tensor:
        """
        Compute the non-dimensional destruction term D_nu*
        D_nu* = c_w1 * f_w * (nu_tilde* / y*)^2
        """
        fw = self.get_fw(
            cw2=cw2,
            cw3=cw3,
            dyU_plus=dyU_plus,
            nu_tilde_star=nu_tilde_star,
            S_tilde_star=S_tilde_star,
            y_star=y_star,
            eps=eps,
            g_clamp=g_clamp,
        )
        Dnu_star = torch.sign(y_star) * (
            cw1 * fw * (nu_tilde_star / torch.clamp(y_star, min=eps)) ** 2
        )
        return Dnu_star

    def get_Tnu_star(
        self,
        sigmav: torch.Tensor,
        cb2: torch.Tensor,
        nu_tilde_star: torch.Tensor,
        y_star: torch.Tensor,
        dynu_star: torch.Tensor,
        dyynu_star: torch.Tensor,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """
        Compute the non-dimensional diffusion term T_star.
        T* = (1/sigma) * [ (1/Re_tau + nu_tilde*) * d^2(nu_tilde*)/dy*^2 + (1 + c_b2) * (d(nu_tilde*)/dy*)^2 ]
        """
        # Note: self.nu represents 1 / Re_tau
        Tnu_star = (
            torch.sign(y_star)
            * (1.0 / torch.clamp(sigmav, min=eps))
            * (
                (self.nu + nu_tilde_star) * dyynu_star
                + (1.0 + cb2) * dynu_star**2
            )
        )
        return Tnu_star

    def get_dnudt_star(
        self,
        sigmav: torch.Tensor,
        cb1: torch.Tensor,
        cb2: torch.Tensor,
        cw2: torch.Tensor,
        cw3: torch.Tensor,
        dyU_plus: torch.Tensor,
        nu_tilde_star: torch.Tensor,
        dynu_star: torch.Tensor,
        dyynu_star: torch.Tensor,
        y_star: torch.Tensor,
        eps: float = 1e-8,
        g_clamp: bool = True,
    ) -> torch.Tensor:
        cw1 = self.get_cw1(sigmav=sigmav, cb1=cb1, cb2=cb2)
        nuT_star = self.get_nuT_star(nu_tilde_star=nu_tilde_star)
        S_tilde_star = self.get_S_tilde_star(
            dyU_plus=dyU_plus,
            nu_tilde_star=nu_tilde_star,
            y_star=y_star,
            nuT_star=nuT_star,
            eps=eps,
        )
        Pnu_star = self.get_Pnu_star(
            cb1=cb1,
            dyU_plus=dyU_plus,
            nu_tilde_star=nu_tilde_star,
            y_star=y_star,
            S_tilde_star=S_tilde_star,
            eps=eps,
        )
        Dnu_star = self.get_Dnu_star(
            cw1=cw1,
            cw2=cw2,
            cw3=cw3,
            dyU_plus=dyU_plus,
            nu_tilde_star=nu_tilde_star,
            y_star=y_star,
            S_tilde_star=S_tilde_star,
            eps=eps,
            g_clamp=g_clamp,
        )
        Tnu_star = self.get_Tnu_star(
            sigmav=sigmav,
            cb2=cb2,
            nu_tilde_star=nu_tilde_star,
            y_star=y_star,
            dynu_star=dynu_star,
            dyynu_star=dyynu_star,
            eps=eps,
        )
        return torch.sign(y_star) * (Pnu_star - Dnu_star + Tnu_star)

    def simple_forward(
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
    ) -> torch.Tensor:
        """
        Stochastic parameters is (N, 5)
        Feature parameters is (N, 5)
        Returns (N,)
        """
        dyU_plus = feature_parameters[:, 0]
        nu_tilde_star = feature_parameters[:, 1]
        y_star = feature_parameters[:, 2]
        dynu_star = feature_parameters[:, 3]
        dyynu_star = feature_parameters[:, 4]

        sigmav = stochastic_parameters[:, 0]
        cb1 = stochastic_parameters[:, 1]
        cb2 = stochastic_parameters[:, 2]
        cw2 = stochastic_parameters[:, 3]
        cw3 = stochastic_parameters[:, 4]

        dnudt_star = self.get_dnudt_star(
            sigmav=sigmav,
            cb1=cb1,
            cb2=cb2,
            cw2=cw2,
            cw3=cw3,
            dyU_plus=dyU_plus,
            nu_tilde_star=nu_tilde_star,
            dynu_star=dynu_star,
            dyynu_star=dyynu_star,
            y_star=y_star,
        )
        return dnudt_star

    def forward(
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
        g_clamp: bool = True,
    ) -> torch.Tensor:
        """
        Stochastic parameters is (N, 5)
        Feature parameters is (M, 5)
        Returns (N,M)
        """
        dyU_plus = feature_parameters[None, :, 0]
        nu_tilde_star = feature_parameters[None, :, 1]
        y_star = feature_parameters[None, :, 2]
        dynu_star = feature_parameters[None, :, 3]
        dyynu_star = feature_parameters[None, :, 4]

        sigmav = stochastic_parameters[:, None, 0]
        cb1 = stochastic_parameters[:, None, 1]
        cb2 = stochastic_parameters[:, None, 2]
        cw2 = stochastic_parameters[:, None, 3]
        cw3 = stochastic_parameters[:, None, 4]

        dnudt_star = self.get_dnudt_star(
            sigmav=sigmav,
            cb1=cb1,
            cb2=cb2,
            cw2=cw2,
            cw3=cw3,
            dyU_plus=dyU_plus,
            nu_tilde_star=nu_tilde_star,
            dynu_star=dynu_star,
            dyynu_star=dyynu_star,
            y_star=y_star,
            eps=1e-8,
            g_clamp=g_clamp,
        )

        # assert not torch.isnan(dnudt).any()
        return dnudt_star
