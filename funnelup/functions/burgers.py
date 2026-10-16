import torch

from funnelup import logger


class LinearBurgers_RHS(torch.nn.Module):
    def __init__(self):
        logger.info("Creating Linear Burgers RHS function")
        super(LinearBurgers_RHS, self).__init__()

        # Stochastic parameter order
        # 0: w1
        # 1: w2
        self.n_stochastic_par = 2
        self.ind_w1 = 0
        self.ind_w2 = 1

        # Feature parameter order
        # 0: dudx
        self.n_feature_par = 1
        self.ind_dudx = 0

    def compute_closure(
        self, w1: torch.Tensor, w2: torch.Tensor, dudx: torch.Tensor
    ) -> torch.Tensor:
        """
        Linear closure term
        """
        closure = ((w1 + w2) * 0.01) ** 2 * abs(dudx)
        return closure

    def simple_forward(
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
    ) -> torch.Tensor:
        """
        Stochastic parameters is (N, 2)
        Feature parameters is (N, 1)
        Returns (N,)
        """
        dudx = feature_parameters[:, self.ind_dudx]

        w1 = stochastic_parameters[:, self.ind_w1]
        w2 = stochastic_parameters[:, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, dudx=dudx)

        return closure

    def forward(
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
    ) -> torch.Tensor:
        """
        Stochastic parameters is (N, 2)
        Feature parameters is (M, 1)
        Returns (N,M)
        """
        dudx = feature_parameters[None, :, self.ind_dudx]

        w1 = stochastic_parameters[:, None, self.ind_w1]
        w2 = stochastic_parameters[:, None, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, dudx=dudx)
        # assert not torch.isnan(closure).any()
        return closure


class NonLinearBurgers_RHS(torch.nn.Module):
    def __init__(self):
        logger.info("Creating Non Linear Burgers RHS function")
        super(NonLinearBurgers_RHS, self).__init__()

        # Stochastic parameter order
        # 0: w1
        # 1: w2
        self.n_stochastic_par = 2
        self.ind_w1 = 0
        self.ind_w2 = 1

        # Feature parameter order
        # 0: dudx
        self.n_feature_par = 1
        self.ind_dudx = 0

    def compute_closure(
        self, w1: torch.Tensor, w2: torch.Tensor, dudx: torch.Tensor
    ) -> torch.Tensor:
        """
        Non linear closure term
        """
        closure = ((w1 * w2) * 0.01) ** 2 * abs(dudx)
        return closure

    def simple_forward(
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
    ) -> torch.Tensor:
        """
        Stochastic parameters is (N, 2)
        Feature parameters is (N, 1)
        Returns (N,)
        """
        dudx = feature_parameters[:, self.ind_dudx]

        w1 = stochastic_parameters[:, self.ind_w1]
        w2 = stochastic_parameters[:, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, dudx=dudx)

        return closure

    def forward(
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
    ) -> torch.Tensor:
        """
        Stochastic parameters is (N, 2)
        Feature parameters is (M, 1)
        Returns (N,M)
        """
        dudx = feature_parameters[None, :, self.ind_dudx]

        w1 = stochastic_parameters[:, None, self.ind_w1]
        w2 = stochastic_parameters[:, None, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, dudx=dudx)
        # assert not torch.isnan(closure).any()
        return closure
