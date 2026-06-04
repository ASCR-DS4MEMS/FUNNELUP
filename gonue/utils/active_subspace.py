"""
Gradient computation for active subspace analysis of GONUE functions.

GONUE function ``f(w, x)`` maps a weight vector ``w`` (functional parameters) and 
an input point ``x`` to a scalar prediction.
For the active subspace we need a scalar function of ``w``.  This  is the point of the
scalarization (we reduce the function of x to a scalar)

The choice of scalarization is not unique and changes active directions.

Scalarizations
* ``MEAN``     — E_x[f(w,x)]        
* ``RMS``      — sqrt(E_x[f(w,x)²])
* ``MSE``      — E_x[(f(w,x) − y)²]
* ``MSE_INV``  — 1 / (E_x[(f(w,x) − y)²] + ε)
* ``KL``       — E_x[y·log(y / f(w,x))] 
"""

from enum import Enum, auto
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class Scalarization(Enum):
    """Reduction of f(w, x_1:M) -> scalar for active subspace gradient.
    Make sure that the scalarization is only one of the type I want
    """

    MEAN = auto()
    RMS = auto()
    MSE = auto()
    MSE_INV = auto()
    KL = auto()


def _scalarize(
    out: torch.Tensor,
    method: Scalarization,
    y_true: Optional[torch.Tensor],
) -> torch.Tensor:
    """Reduce ``(M,)`` output tensor to a scalar.

    Parameters
    ----------
    out:
        BNN predictions for one weight sample, shape ``(M,)``.
    method:
        Which scalarization to apply.
    y_true:
        True labels, shape ``(M,)``.  Required by MSE, MSE_INV, and KL.

    Returns
    -------
    Scalar tensor with ``grad_fn`` attached.
    """
    if method == Scalarization.MEAN:
        return out.mean()

    if method == Scalarization.RMS:
        return out.pow(2).mean().sqrt()

    if y_true is None:
        raise ValueError(f"Scalarization {method.name} requires y_true.")

    if method == Scalarization.MSE:
        return (out - y_true).pow(2).mean()

    if method == Scalarization.MSE_INV:
        return 1.0 / ((out - y_true).pow(2).mean() + 1e-16)

    if method == Scalarization.KL:
        # sum_x y * log(max(y / out, ε))
        eps = out.new_tensor(1e-12)
        return (y_true * torch.log(torch.maximum(y_true / out, eps))).sum()

    raise ValueError(f"Unknown scalarization: {method}")


def compute_active_subspace_gradients(
    func: nn.Module,
    weight_samples: torch.Tensor,
    input_samples: torch.Tensor,
    scalarization: Scalarization = Scalarization.MEAN,
    y_true: Optional[torch.Tensor] = None,
) -> np.ndarray:
    """Compute ds(w)/dw for each weight sample, where s is the chosen scalarization result.

    For each weight vector ``w_i`` in ``weight_samples``, the scalar ``s(w_i)``
    is computed by forward-evaluating ``func(w_i, x_batch)`` and applying
    ``scalarization``.  The gradient ``ds/dw_i`` is  obtained
    with autodifferentiation

    Parameters
    ----------
    func:
        GONUE function with ``forward((N, n_weights), (M, D_X)) -> (N, M)``.
    weight_samples:
        Weight vectors, shape ``(n_samples, n_weights)``.
    input_samples:
        Scaled input features, shape ``(M, D_X)``.
    scalarization:
        How to reduce the (M,) output to a scalar.  Defaults to ``MEAN``.
    y_true:
        True labels, shape ``(M,)``.  Required by MSE, MSE_INV, and KL.

    Returns
    -------
    gradients:
        Gradient matrix, shape ``(n_samples, n_weights)``, float32 numpy array.
    """
    n_samples, n_weights = weight_samples.shape
    device = weight_samples.device
    x = input_samples.to(device).detach()
    y = y_true.to(device).detach() if y_true is not None else None

    gradients = np.empty((n_samples, n_weights), dtype=np.float32)

    for i in range(n_samples):
        w = weight_samples[i].detach().clone().requires_grad_(True)
        out = func.forward(w.unsqueeze(0), x).squeeze(0)  # (M,)
        scalar = _scalarize(out, scalarization, y)
        scalar.backward()
        gradients[i] = w.grad.detach().cpu().numpy()

    return gradients
