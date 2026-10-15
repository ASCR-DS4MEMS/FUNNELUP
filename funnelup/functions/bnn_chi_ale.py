"""
BNN_CHI_ALE: BNN for chi_SFS with spatially-correlated aleatoric uncertainty.

The stochastic parameter vector has 1523 dimensions with shared hidden weights:

    [w_hidden (1480) | w_mu_out (21) | w_sigma_out (21) | w_ale (1)]

    w_mu    = cat([w_hidden, w_mu_out])     -- 1501-dim mu-head weight vector
    w_sigma = cat([w_hidden, w_sigma_out])  -- 1501-dim sigma-head weight vector

    y(x) = mu_phys(w_mu, x) + w_ale * softplus(BNN_sigma(w_sigma, x)) / OTPT_SCALE
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from funnelup.functions.bnn_chi import (
    _OTPT_SCALE,
    BNN_CHI,
    inv_scale_output_lrm_torch,
)

N_HIDDEN = 1480  # shared hidden weights (4 layers: W+b each)
N_OUTPUT = 21  # output layer weights per head (Wout 20 + bout 1)
N_PARAMS = N_HIDDEN + N_OUTPUT + N_OUTPUT + 1  # = 1523


class BNN_CHI_ALE(nn.Module):
    """BNN_CHI with spatially-correlated aleatoric uncertainty.

    Parameters
    ----------
    bnn_mu:
        BNN_CHI loaded with the mu-head posterior (provides hidden priors).
    bnn_sigma:
        BNN_CHI loaded with the sigma-head posterior (sigma output prior only).
    """

    def __init__(self, bnn_mu: BNN_CHI, bnn_sigma: BNN_CHI) -> None:
        super().__init__()
        self.bnn_mu = bnn_mu
        self.bnn_sigma = bnn_sigma

    @classmethod
    def from_file(
        cls, npz_path: str, dtype: torch.dtype = torch.float32
    ) -> "BNN_CHI_ALE":
        """Load both heads from bestLRM10D_posterior.npz."""
        data = np.load(npz_path)
        bnn_mu = BNN_CHI(
            D_X=10,
            D_H=20,
            N_H=4,
            D_Y=1,
            posterior_mu=torch.from_numpy(data["w_mean_mu"]).to(dtype),
            posterior_sigma=torch.from_numpy(data["w_std_mu"]).to(dtype),
        )
        bnn_sigma = BNN_CHI(
            D_X=10,
            D_H=20,
            N_H=4,
            D_Y=1,
            posterior_mu=torch.from_numpy(data["w_mean_sigma"]).to(dtype),
            posterior_sigma=torch.from_numpy(data["w_std_sigma"]).to(dtype),
        )
        return cls(bnn_mu, bnn_sigma)

    def make_joint_posterior(self) -> torch.distributions.Distribution:
        """Joint prior over the 1523-dim stochastic parameter vector.

        Returns
        -------
        Independent Normal with mean/std of shape (1523,).
        """
        dtype = self.bnn_mu.posterior_mu.dtype
        mu = torch.cat(
            [
                self.bnn_mu.posterior_mu[:N_HIDDEN],  # shared hidden means
                self.bnn_mu.posterior_mu[N_HIDDEN:],  # mu output means
                self.bnn_sigma.posterior_mu[N_HIDDEN:],  # sigma output means
                torch.zeros(1, dtype=dtype),  # w_ale mean = 0
            ]
        )
        sigma = torch.cat(
            [
                self.bnn_mu.posterior_sigma[:N_HIDDEN],  # shared hidden stds
                self.bnn_mu.posterior_sigma[N_HIDDEN:],  # mu output stds
                self.bnn_sigma.posterior_sigma[N_HIDDEN:],  # sigma output stds
                torch.ones(1, dtype=dtype),  # w_ale std = 1
            ]
        )
        return torch.distributions.Independent(
            torch.distributions.Normal(mu, sigma),
            reinterpreted_batch_ndims=1,
        )

    def _split(self, theta: torch.Tensor):
        """Split (N, 1523) theta into (w_mu, w_sigma, w_ale)."""
        w_hidden = theta[:, :N_HIDDEN]  # (N, 1480)
        w_mu_out = theta[:, N_HIDDEN : N_HIDDEN + N_OUTPUT]  # (N, 21)
        w_sigma_out = theta[
            :, N_HIDDEN + N_OUTPUT : N_HIDDEN + 2 * N_OUTPUT
        ]  # (N, 21)
        w_ale = theta[:, -1]  # (N,)
        w_mu = torch.cat([w_hidden, w_mu_out], dim=1)  # (N, 1501)
        w_sigma = torch.cat([w_hidden, w_sigma_out], dim=1)  # (N, 1501)
        return w_mu, w_sigma, w_ale

    def forward(
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
    ) -> torch.Tensor:
        """Batched evaluation: N parameter samples x M input points.

        Parameters
        ----------
        stochastic_parameters:
            Shape (N, 1523).
        feature_parameters:
            Scaled inputs, shape (M, 10).

        Returns
        -------
        Physical chi_SFS predictions, shape (N, M).
        """
        w_mu, w_sigma, w_ale = self._split(stochastic_parameters)

        mu_scaled = self.bnn_mu.forward(w_mu, feature_parameters)  # (N, M)
        mu_phys = inv_scale_output_lrm_torch(
            mu_scaled, feature_parameters
        )  # (N, M)

        # (N, M)
        sigma_raw = self.bnn_sigma.forward(w_sigma, feature_parameters)
        sigma_phys = F.softplus(sigma_raw) / float(_OTPT_SCALE)  # (N, M)

        return mu_phys + w_ale.unsqueeze(1) * sigma_phys  # (N, M)

    def simple_forward(
        self,
        stochastic_parameters: torch.Tensor,
        feature_parameters: torch.Tensor,
    ) -> torch.Tensor:
        """Paired evaluation: N parameter samples with N input points.

        Parameters
        ----------
        stochastic_parameters:
            Shape (N, 1523).
        feature_parameters:
            Scaled inputs, shape (N, 10).

        Returns
        -------
        Physical chi_SFS predictions, shape (N,).
        """
        w_mu, w_sigma, w_ale = self._split(stochastic_parameters)

        # (N,)
        mu_scaled = self.bnn_mu.simple_forward(w_mu, feature_parameters)
        mu_phys = inv_scale_output_lrm_torch(
            mu_scaled.unsqueeze(0), feature_parameters
        ).squeeze(
            0
        )  # (N,)

        sigma_raw = self.bnn_sigma.simple_forward(
            w_sigma, feature_parameters
        )  # (N,)
        sigma_phys = F.softplus(sigma_raw) / float(_OTPT_SCALE)  # (N,)

        return mu_phys + w_ale * sigma_phys  # (N,)
