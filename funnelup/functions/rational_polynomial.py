import torch

from funnelup import logger

from .polynomial import torch_polyval


def torch_rational_polyval(
    coeffs: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    """
    (coeffs_1*x^6 + 1)/(coeff_1 * x^6 + coeff_2 *x^6)
    """
    if len(coeffs.shape) == 2:
        # return (coeffs[:,0] * x**6 + 1.0)/(torch.clamp((coeffs[:,0] * x**6 + coeffs[:,1] * x**6), min=0.0)+1e-8)
        return (coeffs[:, 0] * x**6 + 1.0) / (
            coeffs[:, 0] * x**6 + coeffs[:, 1] * x**6
        )
    elif len(coeffs.shape) == 3:
        return (coeffs[:, :, 0] * x**6 + 1.0) / (
            coeffs[:, :, 0] * x**6 + coeffs[:, :, 1] * x**6
        )


class RationalPoly_RHS(torch.nn.Module):
    def __init__(self):

        logger.info("Creating Rational Poly RHS function")
        super(RationalPoly_RHS, self).__init__()

    def simple_forward(
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
    ) -> torch.Tensor:
        if len(feature_parameters.shape) == 2:
            assert feature_parameters.shape[1] == 1
            return torch_rational_polyval(
                stochastic_parameters, feature_parameters[:, 0]
            )
        elif len(feature_parameters.shape) == 1:
            return torch_rational_polyval(
                stochastic_parameters, feature_parameters
            )
        else:
            raise NotImplementedError

    def forward(
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
    ) -> torch.Tensor:
        """
        stochastic_parameters should be of shape (N, d)
        feature_parameters should be of shape (M,)
        """

        assert len(stochastic_parameters.shape) == 2
        assert len(feature_parameters.shape) == 2
        assert feature_parameters.shape[1] == 1

        coeffs = stochastic_parameters[:, None, :]  # becomes (N, 1, d1)
        x = feature_parameters[None, :, 0]  # becomes (1, M)

        # Vectorized rational polynomial evaluation
        y = torch_rational_polyval(coeffs, x)

        return y
