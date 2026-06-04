"""
BNN_CHI: epistemic-only BNN forward pass for chi_SFS prediction.

The BNN uses a mean-field Gaussian (independent) variational posterior.
Weight samples are flat vectors whose layout mirrors the TF/TFP
``batch_differentiable_mlp`` in the original AEGO code:

    [W0 (D_X*D_H), b0 (D_H),
     W1 (D_H*D_H), b1 (D_H), ...,   ← N_H-1 hidden layers
     Wout (D_H*D_Y), bout (D_Y)]

All tensors are in *scaled* space (RobustScaler input, BNN output space).
Use the helper functions ``inv_scale_input`` and ``inv_scale_output_lrm``
to convert to physical space for post-processing.

Scaling constants are derived from the bestLRM10D model fit on the
Scaled_March16_KmeansOutput_AllCase_lrmScale_10D dataset.
"""

import numpy as np
import torch
import torch.nn as nn

from gonue import logger

# -- Input scaler constants (RobustScaler)
# x_scaled = (x_physical - INPT_CENTER) / INPT_SCALE
# Feature order: FC, FCvar, ChicF, alpha, beta, gamma,
#               GradAlphaGradC, GradBetaGradC, GradGammaGradC, FD
_INPT_CENTER = np.array(
    [
        3.57455973e-01,
        2.96461796e-05,
        4.40722379e-02,
        3.44432220e02,
        6.20323429e01,
        -3.91574608e02,
        1.62587551e-02,
        1.33422160e-03,
        -3.32082100e-03,
        8.10392061e-01,
    ],
    dtype=np.float32,
)

_INPT_SCALE = np.array(
    [
        4.76475939e-01,
        4.75729993e-04,
        1.95858757e-01,
        1.07955967e03,
        2.39228536e02,
        1.29767414e03,
        6.73262397e-01,
        6.61980023e-01,
        1.58709593e00,
        1.21835618e00,
    ],
    dtype=np.float32,
)

# -- Output scaler constant (MinMaxScaler scale parameter)
# y_physical = y_bnn / OTPT_SCALE + lrm(x_physical)
_OTPT_SCALE = np.float32(3.4166722)

# -- LRM clip threshold
_MAX_DISS_RATE = np.float32(4.955625499920389)
_LRM_CLIP = np.float32(1.5 * _MAX_DISS_RATE)


# Scaling 

def scale_input(x: np.ndarray) -> np.ndarray:
    """Apply RobustScaler to physical input features.

    Parameters
    ----------
    x:
        Physical input features, shape (..., 10).

    Returns
    -------
    x_scaled:
        Scaled features, shape (..., 10).
    """
    return (x - _INPT_CENTER) / _INPT_SCALE


def inv_scale_input(x_scaled: np.ndarray) -> np.ndarray:
    """Inverse RobustScaler: recover physical input features.

    Parameters
    ----------
    x_scaled:
        Scaled input features, shape (..., 10).

    Returns
    -------
    x_physical:
        Physical input features, shape (..., 10).
    """
    return x_scaled * _INPT_SCALE + _INPT_CENTER


def compute_lrm(x_physical: np.ndarray) -> np.ndarray:
    """Compute the local reference model (LRM) chi_lrm from physical inputs.

    chi_lrm = 0.32 * sqrt(alpha^2 + beta^2 + gamma^2) * max(cvar, 0)
    clipped at 1.5 * max_diss_rate.

    Parameters
    ----------
    x_physical:
        Physical input features, shape (M, 10).

    Returns
    -------
    lrm:
        LRM values, shape (M,).
    """
    alpha = x_physical[:, 3]
    beta = x_physical[:, 4]
    gamma = x_physical[:, 5]
    cvar = x_physical[:, 1]
    lrm = (
        0.32
        * np.sqrt(alpha**2 + beta**2 + gamma**2)
        * np.clip(cvar, 0.0, None)
    )
    return np.clip(lrm, 0.0, float(_LRM_CLIP))


def inv_scale_output_lrm(
    y_bnn: np.ndarray,
    x_scaled: np.ndarray,
    output_factor: float = 1.0,
) -> np.ndarray:
    """Convert BNN scaled output to physical chi_SFS.

    y_physical = (y_bnn / OTPT_SCALE + lrm(inv_scale_input(x_scaled))) / output_factor

    Parameters
    ----------
    y_bnn:
        BNN output in scaled space, shape (M,) or (N, M).
    x_scaled:
        Scaled input features, shape (M, 10).
    output_factor:
        Divisor applied to the full inverse-scaled output.  Set to 2 to match
        the reference bestLRM10D figures; defaults to 1 (no extra scaling).

    Returns
    -------
    y_physical:
        Physical chi_SFS values, shape (M,) or (N, M).
    """
    x_physical = inv_scale_input(x_scaled)
    lrm = compute_lrm(x_physical)  # (M,)
    return (y_bnn / _OTPT_SCALE + lrm) / output_factor



def inv_scale_output_lrm_torch(
    y_bnn: torch.Tensor,
    x_scaled: torch.Tensor,
) -> torch.Tensor:
    """Torch version of inv_scale_output_lrm (output_factor=1) for use inside training.

    Parameters
    ----------
    y_bnn:
        BNN output in scaled space, shape (N, M).
    x_scaled:
        Scaled input features, shape (M, 10), on any device.

    Returns
    -------
    Physical chi_SFS values, shape (N, M), same device as y_bnn.
    """
    device = y_bnn.device
    inpt_scale = torch.from_numpy(_INPT_SCALE).to(device)   # (10,)
    inpt_center = torch.from_numpy(_INPT_CENTER).to(device)  # (10,)

    x_physical = x_scaled * inpt_scale + inpt_center  # (M, 10)
    alpha = x_physical[:, 3]
    beta  = x_physical[:, 4]
    gamma = x_physical[:, 5]
    cvar  = x_physical[:, 1]
    lrm = (
        0.32
        * torch.sqrt(alpha**2 + beta**2 + gamma**2)
        * torch.clamp(cvar, min=0.0)
    )
    lrm = torch.clamp(lrm, max=float(_LRM_CLIP))  # (M,)

    return y_bnn / float(_OTPT_SCALE) + lrm  # (N, M) + (M,) broadcasts


class BNN_CHI_Physical(nn.Module):
    """Wraps BNN_CHI to return physical-space chi_SFS for use as a training RHS.

    Parameters
    ----------
    bnn:
        A loaded BNN_CHI instance.
    shift:
        If True, treats functional_parameters as centred deviations ``w - mu``
        and adds ``posterior_mu`` back before the BNN forward pass.  Set this
        when the encoder operates on ``diff = w - mu`` (diff-mean variant).
    """

    def __init__(self, bnn: "BNN_CHI", shift: bool = False) -> None:
        super().__init__()
        self.bnn = bnn
        self.shift = shift

    def _full_weights(self, functional_parameters: torch.Tensor) -> torch.Tensor:
        if self.shift:
            return functional_parameters + self.bnn.posterior_mu.to(
                functional_parameters.device
            )
        return functional_parameters

    def forward(
        self, functional_parameters: torch.Tensor, input_parameters: torch.Tensor
    ) -> torch.Tensor:
        w = self._full_weights(functional_parameters)
        return inv_scale_output_lrm_torch(self.bnn.forward(w, input_parameters), input_parameters)

    def simple_forward(
        self, functional_parameters: torch.Tensor, input_parameters: torch.Tensor
    ) -> torch.Tensor:
        w = self._full_weights(functional_parameters)
        scaled = self.bnn.simple_forward(w, input_parameters)
        return inv_scale_output_lrm_torch(scaled.unsqueeze(0), input_parameters).squeeze(0)


def _n_weights(D_X: int, D_H: int, N_H: int, D_Y: int) -> int:
    """Total number of weights (kernel + bias) for a fully-connected MLP."""
    return (D_X + 1) * D_H + D_H * (D_H + 1) * (N_H - 1) + (D_H + 1) * D_Y


class BNN_CHI(nn.Module):
    """Epistemic BNN forward pass for chi_SFS (scaled space).
    Conversion to physical space happens differently

    * ``forward(functional_parameters, input_parameters)``  -> (N, M) tensor
      N weight samples × M input points.

    * ``simple_forward(functional_parameters, input_parameters)`` -> (N,) tensor
      paired evaluation, N = M.

    Parameters
    ----------
    D_X:
        Input dimension (default 10).
    D_H:
        Hidden layer width (default 20).
    N_H:
        Number of hidden layers (default 4).
    D_Y:
        Output dimension (default 1).
    posterior_mu:
        Posterior mean, shape (n_weights,).
    posterior_sigma:
        Posterior standard deviation, shape (n_weights,).
    """

    def __init__(
        self,
        D_X: int,
        D_H: int,
        N_H: int,
        D_Y: int,
        posterior_mu: torch.Tensor,
        posterior_sigma: torch.Tensor,
    ) -> None:
        super().__init__()
        self.D_X = D_X
        self.D_H = D_H
        self.N_H = N_H
        self.D_Y = D_Y

        expected = _n_weights(D_X, D_H, N_H, D_Y)
        assert posterior_mu.shape == (
            expected,
        ), f"Expected posterior_mu shape ({expected},), got {posterior_mu.shape}"
        assert posterior_sigma.shape == (
            expected,
        ), f"Expected posterior_sigma shape ({expected},), got {posterior_sigma.shape}"
        assert torch.all(
            posterior_sigma > 0
        ), "posterior_sigma must be strictly positive"

        # Tensor of the models that are not trainable because they are buffers
        self.register_buffer("posterior_mu", posterior_mu)
        self.register_buffer("posterior_sigma", posterior_sigma)

        logger.info(
            f"BNN_CHI: D_X={D_X}, D_H={D_H}, N_H={N_H}, D_Y={D_Y},"
            f" n_weights={expected}"
        )

    # Constructor from file 
    @classmethod
    def from_file(
        cls,
        npz_path: str,
        D_X: int = 10,
        D_H: int = 20,
        N_H: int = 4,
        D_Y: int = 1,
    ) -> "BNN_CHI":
        """Load BNN_CHI from an .npz file obtained by ``bnn_utils/extract_posterior.py``.
        (so that we don't always pass numpy arrays)

        Parameters
        ----------
        npz_path:
            Path to ``bnn_utils/bestLRM10D_posterior.npz``.
        D_X, D_H, N_H, D_Y:
            Architecture hyperparameters (defaults match bestLRM10D).

        Returns
        -------
        BNN_CHI object.
        """
        data = np.load(npz_path)
        mu = torch.from_numpy(data["w_mean_mu"].astype(np.float32))
        sigma = torch.from_numpy(data["w_std_mu"].astype(np.float32))
        return cls(
            D_X=D_X,
            D_H=D_H,
            N_H=N_H,
            D_Y=D_Y,
            posterior_mu=mu,
            posterior_sigma=sigma,
        )

    def sample_weights(self, n_samples: int) -> torch.Tensor:
        """Draw weight vectors from the multivariate normal posterior N(mu, sigma).

        Parameters
        ----------
        n_samples:
            Number of weight samples to draw.

        Returns
        -------
        Tensor of shape (n_samples, n_weights).
        """
        device = self.posterior_mu.device
        dtype = self.posterior_mu.dtype
        eps = torch.randn(n_samples, len(self.posterior_mu), device=device, dtype=dtype)
        return self.posterior_mu + eps * self.posterior_sigma


    # -- utils 

    def _unpack_weights(
        self, w: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """get weight and biased from numpy array of parameters (called weight a bit abusively)

        Parameters
        ----------
        w:
            Weight vectors, shape (N, n_weights).

        Returns
        -------
        List of (W, b) tuples: one for each hidden layer followed by the
        output layer.  W has shape (N, in_dim, out_dim); b has shape
        (N, 1, out_dim)
        """
        N, pos = w.shape[0], 0

        def _next(
            in_dim: int, out_dim: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # Pointer of where we are in the weight array
            # We need non local because otherwise this creates an issue when we update pos
            nonlocal pos
            # select weight
            W = w[:, pos : pos + in_dim * out_dim].reshape(N, in_dim, out_dim)
            # advance pointer
            pos += in_dim * out_dim
            # select the biases 
            b = w[:, pos : pos + out_dim].reshape(N, 1, out_dim)
            # advance pointer
            pos += out_dim
            # done with layer
            return W, b

        layers = [_next(self.D_X, self.D_H)]
        for _ in range(self.N_H - 1):
            layers.append(_next(self.D_H, self.D_H))

        # Special case for last layer
        layers.append(_next(self.D_H, self.D_Y))
        return layers

    def _forward_batch(
        self,
        w: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Batched MLP forward pass.

        Parameters
        ----------
        w:
            Weight vectors, shape (N, n_weights).
        x:
            Input tensor, shape (N, M, D_X). Need to be repeated

        Returns
        -------
        Output tensor, shape (N, M, D_Y).
        """
        *hidden_layers, output_layer = self._unpack_weights(w)
        h = x
        for W, b in hidden_layers:
            h = torch.sigmoid(torch.bmm(h, W) + b)
        W, b = output_layer
        return torch.bmm(h, W) + b

    # -- public interface

    def forward(
        self,
        functional_parameters: torch.Tensor,
        input_parameters: torch.Tensor,
    ) -> torch.Tensor:
        """Batched BNN evaluation: N weight samples x M input points.

        Parameters
        ----------
        functional_parameters:
            Weight vectors, shape (N, n_weights).
        input_parameters:
            Scaled input features, shape (M, D_X).

        Returns
        -------
        Scaled predictions, shape (N, M, D_Y).
        """
        N = functional_parameters.shape[0]
        # transfor input_parameters : (M, D_X) -> (N, M, D_X)
        x = input_parameters.unsqueeze(0).expand(N, -1, -1)
        out = self._forward_batch(functional_parameters, x)  # (N, M, D_Y)
        return out.squeeze(-1)  # (N, M)

    def simple_forward(
        self,
        functional_parameters: torch.Tensor,
        input_parameters: torch.Tensor,
    ) -> torch.Tensor:
        """Paired BNN evaluation: N weight samples with N input points (N == M).

        Parameters
        ----------
        functional_parameters:
            Weight vectors, shape (N, n_weights).
        input_parameters:
            Scaled input features, shape (N, D_X).

        Returns
        -------
        Scaled predictions, shape (N,).
        """
        x = input_parameters.unsqueeze(1)  # (N, 1, D_X)
        out = self._forward_batch(functional_parameters, x)  # (N, 1, D_Y)
        return out.squeeze(-1).squeeze(-1)  # (N,)
