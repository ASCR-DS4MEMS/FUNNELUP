import torch

from gonue import logger


class LinearBurgers_RHS(torch.nn.Module):
    def __init__(self):
        logger.info("Creating Linear Burgers RHS function")
        super(LinearBurgers_RHS, self).__init__()

        # Function Parameter order
        # 0: w1
        # 1: w2
        self.n_function_par = 2
        self.ind_w1 = 0
        self.ind_w2 = 1

        # Input Parameters order
        # 0: dudx
        self.n_input_par = 1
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
        self, function_parameters: torch.Tensor, input_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Function parameters is (N, 2)
        Input parameters is (N, 1)
        Returns (N,)
        """
        dudx = input_parameters[:, self.ind_dudx]

        w1 = function_parameters[:, self.ind_w1]
        w2 = function_parameters[:, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, dudx=dudx)

        return closure

    def forward(
        self, function_parameters: torch.Tensor, input_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Function parameters is (N, 2)
        Input parameters is (M, 1)
        Returns (N,M)
        """
        dudx = input_parameters[None, :, self.ind_dudx]

        w1 = function_parameters[:, None, self.ind_w1]
        w2 = function_parameters[:, None, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, dudx=dudx)
        # assert not torch.isnan(closure).any()
        return closure


class NonLinearBurgers_RHS(torch.nn.Module):
    def __init__(self):
        logger.info("Creating Non Linear Burgers RHS function")
        super(NonLinearBurgers_RHS, self).__init__()

        # Function Parameter order
        # 0: w1
        # 1: w2
        self.n_function_par = 2
        self.ind_w1 = 0
        self.ind_w2 = 1

        # Input Parameters order
        # 0: dudx
        self.n_input_par = 1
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
        self, function_parameters: torch.Tensor, input_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Function parameters is (N, 2)
        Input parameters is (N, 1)
        Returns (N,)
        """
        dudx = input_parameters[:, self.ind_dudx]

        w1 = function_parameters[:, self.ind_w1]
        w2 = function_parameters[:, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, dudx=dudx)

        return closure

    def forward(
        self, function_parameters: torch.Tensor, input_parameters: torch.Tensor
    ) -> torch.Tensor:
        """
        Function parameters is (N, 2)
        Input parameters is (M, 1)
        Returns (N,M)
        """
        dudx = input_parameters[None, :, self.ind_dudx]

        w1 = function_parameters[:, None, self.ind_w1]
        w2 = function_parameters[:, None, self.ind_w2]

        closure = self.compute_closure(w1=w1, w2=w2, dudx=dudx)
        # assert not torch.isnan(closure).any()
        return closure
