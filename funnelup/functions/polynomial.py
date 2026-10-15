import torch

from funnelup import logger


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
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
    ) -> torch.Tensor:
        if len(feature_parameters.shape) == 2:
            assert feature_parameters.shape[1] == 1
            return torch_polyval(
                stochastic_parameters, feature_parameters[:, 0]
            )
        elif len(feature_parameters.shape) == 1:
            return torch_polyval(stochastic_parameters, feature_parameters)
        else:
            raise NotImplementedError

    def forward(
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
    ) -> torch.Tensor:
        """
        stochastic_parameters should be of shape (N, d)
        feature_parameters should be of shape (M,1)
        returns a (N, M) array
        """

        assert len(stochastic_parameters.shape) == 2
        assert len(feature_parameters.shape) == 2
        assert feature_parameters.shape[1] == 1

        coeffs = stochastic_parameters[:, None, :]  # becomes (N, 1, d1)
        x = feature_parameters[None, :, 0]  # becomes (1, M)

        # Vectorized polynomial evaluation
        y = torch_polyval(coeffs, x)

        # assert not torch.isnan(y).any()
        return y
