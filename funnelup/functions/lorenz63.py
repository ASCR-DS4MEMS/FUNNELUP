import torch

from funnelup import logger


class LinearLorenz63_RHS(torch.nn.Module):
    def __init__(self):
        logger.info("Creating Linear Lorenz 63 RHS function")
        super(LinearLorenz63_RHS, self).__init__()

        # Stochastic parameter order
        # 0: w1
        # 1: w2
        self.n_stochastic_par = 2
        self.ind_w1 = 0
        self.ind_w2 = 1

        # Feature parameter order
        # 0: y
        self.n_feature_par = 1
        self.ind_y = 0

    def compute_closure(
        self, w1: torch.Tensor, w2: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        """
        Linear closure term
        """
        closure = (w1 + w2) * y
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
        y = feature_parameters[:, self.ind_y]

        w1 = stochastic_parameters[:, self.ind_w1]
        w2 = stochastic_parameters[:, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, y=y)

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
        y = feature_parameters[None, :, self.ind_y]

        w1 = stochastic_parameters[:, None, self.ind_w1]
        w2 = stochastic_parameters[:, None, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, y=y)
        # assert not torch.isnan(closure).any()
        return closure


class NonLinearLorenz63_RHS(torch.nn.Module):
    def __init__(self):
        logger.info("Creating Non Linear Lorenz 63 RHS function")
        super(NonLinearLorenz63_RHS, self).__init__()

        # Stochastic parameter order
        # 0: w1
        # 1: w2
        self.n_stochastic_par = 2
        self.ind_w1 = 0
        self.ind_w2 = 1

        # Feature parameter order
        # 0: y
        self.n_feature_par = 1
        self.ind_y = 0

    def compute_closure(
        self, w1: torch.Tensor, w2: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        """
        Non linear closure term
        """
        closure = (w1 * w2) * y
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
        y = feature_parameters[:, self.ind_y]

        w1 = stochastic_parameters[:, self.ind_w1]
        w2 = stochastic_parameters[:, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, y=y)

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
        y = feature_parameters[None, :, self.ind_y]

        w1 = stochastic_parameters[:, None, self.ind_w1]
        w2 = stochastic_parameters[:, None, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, y=y)
        # assert not torch.isnan(closure).any()
        return closure
