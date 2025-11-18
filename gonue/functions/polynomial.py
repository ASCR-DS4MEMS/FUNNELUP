import torch

from gonue import logger


def torch_polyval(
    coeffs: torch.Tensor | np.ndarray, x: torch.Tensor
) -> torch.Tensor:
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
    def __init__(self, function_parameters: torch.Tensor | None):

        logger.info("Creating Poly RHS function")
        super(Poly_RHS, self).__init__()

    def simple_forward(
        function_parameters: torch.Tensor, input_parameters: torch.Tensor
    ) -> torch.Tensor:
        return torch.polyval(function_parameters, input_parameters)

    def forward(
        self,
        functional_parameters: torch.Tensor,
        input_parameters: torch.Tensor,
    ) -> torch.Tensor:
        """
        functional_parameters: (N, d1)
        input_parameters: (M, d2)
        """
        coeffs = functional_parameters[:, None, :]  # becomes (N, 1, d1)
        x = input_parameters[None, :, :]  # becomes (1, M, d2)

        # Vectorized polynomial evaluation
        y = torch_polyval(coeffs, x)

        return y
