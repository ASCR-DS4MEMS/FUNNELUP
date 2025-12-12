import torch

from gonue import logger


def torch_polyval(coeffs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    Do np.polyval in pytorch via horner's rule
    https://discuss.pytorch.org/t/polynomial-evaluation-by-horner-rule/67124

    Parameters
    ----------
    coeffs : torch.Tensor|np.ndarray
        poly coeff
    x : torch.Tensor
        value at which to evaluate the polynomial
    Returns
    -------
    outputs : torch.Tensor
        polynomial evaluation as a tensor
    """
    y = torch.zeros_like(x)
    for c in coeffs.unbind(dim=-1):
        y = y * x + c
    return y


class Poly_RHS(torch.nn.Module):
    def __init__(self):

        logger.info("Creating Poly RHS function")
        super(Poly_RHS, self).__init__()

    def simple_forward(
        self, function_parameters: torch.Tensor, input_parameters: torch.Tensor
    ) -> torch.Tensor:
        if len(input_parameters.shape) == 2:
            assert input_parameters.shape[1] == 1
            return torch_polyval(function_parameters, input_parameters[:, 0])
        elif len(input_parameters.shape) == 1:
            return torch_polyval(function_parameters, input_parameters)
        else:
            raise NotImplementedError

    def forward(
        self,
        functional_parameters: torch.Tensor,
        input_parameters: torch.Tensor,
    ) -> torch.Tensor:
        """
        functional_parameters should be of shape (N, d)
        input_parameters should be of shape (M,1)
        returns a (N, M) array
        """

        assert len(functional_parameters.shape) == 2
        assert len(input_parameters.shape) == 2
        assert input_parameters.shape[1] == 1

        coeffs = functional_parameters[:, None, :]  # becomes (N, 1, d1)
        x = input_parameters[None, :, 0]  # becomes (1, M)

        # Vectorized polynomial evaluation
        y = torch_polyval(coeffs, x)

        # assert not torch.isnan(y).any()
        return y
