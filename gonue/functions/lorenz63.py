import torch

from gonue import logger


class LinearLorenz63_RHS(torch.nn.Module):
    def __init__(self):
        logger.info("Creating Linear Lorenz 63 RHS function")
        super(LinearLorenz63_RHS, self).__init__()

        # Function Parameter order
        # 0: w1
        # 1: w2
        self.n_function_par = 2
        self.ind_w1 = 0
        self.ind_w2 = 1

        # Input Parameters order
        # 0: y
        self.n_input_par = 1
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
        self, function_parameters: torch.Tensor, input_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Function parameters is (N, 2)
        Input parameters is (N, 1)
        Returns (N,)
        """
        y = input_parameters[:, self.ind_y]

        w1 = function_parameters[:, self.ind_w1]
        w2 = function_parameters[:, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, y=y)

        return closure

    def forward(
        self, function_parameters: torch.Tensor, input_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Function parameters is (N, 2)
        Input parameters is (M, 1)
        Returns (N,M)
        """
        y = input_parameters[None, :, self.ind_y]

        w1 = function_parameters[:, None, self.ind_w1]
        w2 = function_parameters[:, None, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, y=y)
        # assert not torch.isnan(closure).any()
        return closure


class NonLinearLorenz63_RHS(torch.nn.Module):
    def __init__(self):
        logger.info("Creating Non Linear Lorenz 63 RHS function")
        super(NonLinearLorenz63_RHS, self).__init__()

        # Function Parameter order
        # 0: w1
        # 1: w2
        self.n_function_par = 2
        self.ind_w1 = 0
        self.ind_w2 = 1

        # Input Parameters order
        # 0: y
        self.n_input_par = 1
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
        self, function_parameters: torch.Tensor, input_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Function parameters is (N, 2)
        Input parameters is (N, 1)
        Returns (N,)
        """
        y = input_parameters[:, self.ind_y]

        w1 = function_parameters[:, self.ind_w1]
        w2 = function_parameters[:, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, y=y)

        return closure

    def forward(
        self, function_parameters: torch.Tensor, input_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Function parameters is (N, 2)
        Input parameters is (M, 1)
        Returns (N,M)
        """
        y = input_parameters[None, :, self.ind_y]

        w1 = function_parameters[:, None, self.ind_w1]
        w2 = function_parameters[:, None, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, y=y)
        # assert not torch.isnan(closure).any()
        return closure
