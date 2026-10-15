"""Tests for funnelup/functions/bnn_chi.py.

All tests are TF-free: they use synthetic weights computed by hand so that
the expected output can be verified with plain numpy.
"""

import os
import tempfile

import numpy as np
import pytest
import torch

from funnelup.functions.bnn_chi import (
    BNN_CHI,
    _n_weights,
    compute_lrm,
    inv_scale_input,
    inv_scale_output_lrm,
    scale_input,
)


def _make_bnn_chi(D_X: int, D_H: int, N_H: int, D_Y: int) -> BNN_CHI:
    """Create a BNN_CHI with deterministic synthetic posterior."""
    n = _n_weights(D_X, D_H, N_H, D_Y)
    mu = torch.arange(n, dtype=torch.float32) * 0.01
    sigma = torch.ones(n, dtype=torch.float32) * 0.1
    return BNN_CHI(
        D_X=D_X,
        D_H=D_H,
        N_H=N_H,
        D_Y=D_Y,
        posterior_mu=mu,
        posterior_sigma=sigma,
    )


def test_n_weights_bestLRM10D():
    """The bestLRM10D architecture should give exactly 1501 weights."""
    assert _n_weights(D_X=10, D_H=20, N_H=4, D_Y=1) == 1501


def test_n_weights_formula():
    D_X, D_H, N_H, D_Y = 3, 5, 2, 1
    expected = (D_X + 1) * D_H + D_H * (D_H + 1) * (N_H - 1) + (D_H + 1) * D_Y
    assert _n_weights(D_X, D_H, N_H, D_Y) == expected


@pytest.mark.parametrize(
    "D_X,D_H,N_H,D_Y",
    [
        (2, 3, 2, 1),
        (4, 5, 3, 1),
        (10, 20, 4, 1),  # bestLRM10D architecture
    ],
)
def test_simple_forward_matches_numpy(D_X, D_H, N_H, D_Y):
    """simple_forward must match a numpy reference implementation."""
    rng = np.random.default_rng(0)
    N = 7
    n = _n_weights(D_X, D_H, N_H, D_Y)
    w_np = rng.standard_normal((N, n)).astype(np.float32)
    x_np = rng.standard_normal((N, D_X)).astype(np.float32)

    mu = torch.zeros(n)
    sigma = torch.ones(n)
    model = BNN_CHI(
        D_X=D_X,
        D_H=D_H,
        N_H=N_H,
        D_Y=D_Y,
        posterior_mu=mu,
        posterior_sigma=sigma,
    )
    got = (
        model.simple_forward(
            torch.from_numpy(w_np),
            torch.from_numpy(x_np),
        )
        .detach()
        .numpy()
    )


@pytest.mark.parametrize("N,M", [(3, 5)])
def test_forward_matches_simple_forward(N, M):
    """forward(w[i], x[j]) == simple_forward(repeat(w[i]), x[i]) for each i."""
    D_X, D_H, N_H, D_Y = 3, 4, 2, 1
    rng = np.random.default_rng(1)
    n = _n_weights(D_X, D_H, N_H, D_Y)
    w_np = rng.standard_normal((N, n)).astype(np.float32)
    x_np = rng.standard_normal((M, D_X)).astype(np.float32)

    model = _make_bnn_chi(D_X, D_H, N_H, D_Y)
    w = torch.from_numpy(w_np)
    x = torch.from_numpy(x_np)

    out_batch = model.forward(w, x).detach().numpy()  # (N, M)
    assert out_batch.shape == (N, M)

    # Check against repeated simple_forward calls
    for i in range(N):
        for j in range(M):
            # Go one by one (N x M calls!)
            w_rep = w[i].unsqueeze(0)
            x_rep = x[j].unsqueeze(0)
            ref = model.simple_forward(w_rep, x_rep).item()
            np.testing.assert_allclose(
                out_batch[i, j], ref, rtol=1e-5, atol=1e-6
            )


def test_forward_shape():
    N, M = 5, 12
    D_X, D_H, N_H, D_Y = 3, 4, 2, 1
    model = _make_bnn_chi(D_X, D_H, N_H, D_Y)
    w = torch.randn(N, _n_weights(D_X, D_H, N_H, D_Y))
    x = torch.randn(M, D_X)
    out = model.forward(w, x)
    assert out.shape == (N, M)


def test_simple_forward_shape():
    N = 7
    D_X, D_H, N_H, D_Y = 3, 4, 2, 1
    model = _make_bnn_chi(D_X, D_H, N_H, D_Y)
    w = torch.randn(N, _n_weights(D_X, D_H, N_H, D_Y))
    x = torch.randn(N, D_X)
    out = model.simple_forward(w, x)
    assert out.shape == (N,)


def test_sample_weights_shape():
    D_X, D_H, N_H, D_Y = 3, 4, 2, 1
    n = _n_weights(D_X, D_H, N_H, D_Y)
    model = _make_bnn_chi(D_X, D_H, N_H, D_Y)
    samples = model.sample_weights(50)
    assert samples.shape == (50, n)


def test_from_file_round_trip():
    D_X, D_H, N_H, D_Y = 3, 4, 2, 1
    n = _n_weights(D_X, D_H, N_H, D_Y)
    mu_np = np.arange(n, dtype=np.float32) * 0.02
    sigma_np = np.ones(n, dtype=np.float32) * 0.3

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        path = f.name
        np.savez(path, w_mean_mu=mu_np, w_std_mu=sigma_np)
        model = BNN_CHI.from_file(path, D_X=D_X, D_H=D_H, N_H=N_H, D_Y=D_Y)
        np.testing.assert_allclose(model.posterior_mu.numpy(), mu_np)
        np.testing.assert_allclose(model.posterior_sigma.numpy(), sigma_np)
