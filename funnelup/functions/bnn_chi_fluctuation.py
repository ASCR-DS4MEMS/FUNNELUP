"""
Fluctuation of the BNN chi prediction about its posterior-mean weights,
for two-stage goal-oriented embeddings:

    chi(w, x) = chi(w_mean, x) + [chi(w, x) - chi(w_mean, x)]

Stage 1 is the deterministic BNN at the posterior-mean weights; stage 2
embeds the fluctuation, parameterized by the standardized weight
fluctuation v = (w - w_mean) / sigma ~ N(0, I).
"""

import torch
import torch.nn as nn

from funnelup import logger
from funnelup.functions.bnn_chi import BNN_CHI, BNN_CHI_Physical


class BNN_CHI_Fluctuation(nn.Module):
    """Fluctuation of the BNN chi prediction about the posterior mean.

    Accepts a ``BNN_CHI`` (fluctuation in scaled space) or a
    ``BNN_CHI_Physical`` (fluctuation in physical space, i.e.
    ``inv_scale_output_lrm(bnn(w, x)) - inv_scale_output_lrm(bnn(w_mean, x))``).

    * ``forward((N, n_weights) standardized, (M, D_X)) -> (N, M)``:
      ``chi(w_mean + sigma * v, x) - chi(w_mean, x)``
    * ``simple_forward((N, n_weights) standardized, (N, D_X)) -> (N,)``

    v = 0 reproduces the mean prediction, and the standardization keeps
    encoder inputs and decoder outputs O(1) (the raw sigma components span
    ~7 decades). Use ``standardize`` / ``unstandardize`` to convert between
    full weights w and standardized fluctuations v.
    """

    def __init__(self, bnn: BNN_CHI | BNN_CHI_Physical):
        logger.info("Creating BNN_CHI fluctuation RHS")
        super().__init__()
        self.rhs = bnn
        # Posterior buffers live on the underlying BNN_CHI
        self.bnn = bnn.bnn if isinstance(bnn, BNN_CHI_Physical) else bnn

    @property
    def mu(self) -> torch.Tensor:
        return self.bnn.posterior_mu

    @property
    def sigma(self) -> torch.Tensor:
        return self.bnn.posterior_sigma

    def standardize(self, weights: torch.Tensor) -> torch.Tensor:
        """(w - w_mean) / sigma, matching the device/dtype of the input."""
        return (weights - self.mu.to(weights)) / self.sigma.to(weights)

    def unstandardize(
        self, standardized_weights: torch.Tensor
    ) -> torch.Tensor:
        """w_mean + sigma * v, matching the device/dtype of the input."""
        mu = self.mu.to(standardized_weights)
        sigma = self.sigma.to(standardized_weights)
        return mu + sigma * standardized_weights

    def forward(
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
    ) -> torch.Tensor:
        w = self.unstandardize(stochastic_parameters)
        mu = self.mu.to(w)
        with torch.no_grad():
            chi_mean = self.rhs(mu.unsqueeze(0), feature_parameters)  # (1, M)
        return self.rhs(w, feature_parameters) - chi_mean

    def simple_forward(
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
    ) -> torch.Tensor:
        w = self.unstandardize(stochastic_parameters)
        mu_rows = self.mu.to(w).expand_as(w)
        with torch.no_grad():
            chi_mean = self.rhs.simple_forward(mu_rows, feature_parameters)
        return self.rhs.simple_forward(w, feature_parameters) - chi_mean
