"""Tests for funnelup/functions/bnn_chi_ale.py."""

import tempfile

import numpy as np
import pytest
import torch

from funnelup.functions.bnn_chi import _n_weights
from funnelup.functions.bnn_chi_ale import (
    BNN_CHI_ALE,
    N_HIDDEN,
    N_OUTPUT,
    N_PARAMS,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_D_X, _D_H, _N_H, _D_Y = 10, 20, 4, 1
_N_WEIGHTS = _n_weights(_D_X, _D_H, _N_H, _D_Y)  # 1501


def _make_bnn_chi_ale(seed: int = 0) -> BNN_CHI_ALE:
    """BNN_CHI_ALE with deterministic synthetic posteriors (no file needed)."""
    rng = np.random.default_rng(seed)
    # mu-head posterior
    mu_mu = rng.standard_normal(_N_WEIGHTS).astype(np.float32) * 0.1
    std_mu = (
        np.abs(rng.standard_normal(_N_WEIGHTS).astype(np.float32)) * 0.05
        + 1e-3
    )
    # sigma-head posterior
    mu_sig = rng.standard_normal(_N_WEIGHTS).astype(np.float32) * 0.1
    std_sig = (
        np.abs(rng.standard_normal(_N_WEIGHTS).astype(np.float32)) * 0.05
        + 1e-3
    )

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        path = f.name
    np.savez(
        path,
        w_mean_mu=mu_mu,
        w_std_mu=std_mu,
        w_mean_sigma=mu_sig,
        w_std_sigma=std_sig,
    )
    return BNN_CHI_ALE.from_file(path)


def _sample_theta(
    bnn_ale: BNN_CHI_ALE, N: int, seed: int = 42
) -> torch.Tensor:
    """Sample N joint parameter vectors from the posterior."""
    torch.manual_seed(seed)
    joint = bnn_ale.make_joint_posterior()
    return joint.sample((N,)).float()


def test_from_file_round_trip():
    rng = np.random.default_rng(7)
    mu_mu = rng.standard_normal(_N_WEIGHTS).astype(np.float32)
    std_mu = np.abs(rng.standard_normal(_N_WEIGHTS)).astype(np.float32) + 1e-3
    mu_sig = rng.standard_normal(_N_WEIGHTS).astype(np.float32)
    std_sig = np.abs(rng.standard_normal(_N_WEIGHTS)).astype(np.float32) + 1e-3

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        path = f.name
    np.savez(
        path,
        w_mean_mu=mu_mu,
        w_std_mu=std_mu,
        w_mean_sigma=mu_sig,
        w_std_sigma=std_sig,
    )

    # Make from file
    bnn_ale = BNN_CHI_ALE.from_file(path)

    np.testing.assert_allclose(bnn_ale.bnn_mu.posterior_mu.numpy(), mu_mu)
    np.testing.assert_allclose(bnn_ale.bnn_mu.posterior_sigma.numpy(), std_mu)
    np.testing.assert_allclose(bnn_ale.bnn_sigma.posterior_mu.numpy(), mu_sig)
    np.testing.assert_allclose(
        bnn_ale.bnn_sigma.posterior_sigma.numpy(), std_sig
    )


def test_joint_posterior_w_ale_prior():
    """w_ale slot (last dim) must have prior N(0, 1)."""
    bnn_ale = _make_bnn_chi_ale()
    joint = bnn_ale.make_joint_posterior()
    assert joint.base_dist.loc[-1].item() == pytest.approx(0.0)
    assert joint.base_dist.scale[-1].item() == pytest.approx(1.0)


def test_split_shapes():
    bnn_ale = _make_bnn_chi_ale()
    N = 5
    theta = _sample_theta(bnn_ale, N)
    w_mu, w_sigma, w_ale = bnn_ale._split(theta)
    assert w_mu.shape == (N, _N_WEIGHTS)
    assert w_sigma.shape == (N, _N_WEIGHTS)
    assert w_ale.shape == (N,)


def test_split_hidden_shared():
    """w_mu and w_sigma must share the same hidden weights."""
    bnn_ale = _make_bnn_chi_ale()
    theta = _sample_theta(bnn_ale, 4)
    w_mu, w_sigma, _ = bnn_ale._split(theta)
    np.testing.assert_array_equal(
        w_mu[:, :N_HIDDEN].numpy(), w_sigma[:, :N_HIDDEN].numpy()
    )


def test_split_output_layers_differ():
    """mu-head and sigma-head output weights should differ (sampled independently)."""
    bnn_ale = _make_bnn_chi_ale()
    torch.manual_seed(0)
    joint = bnn_ale.make_joint_posterior()
    theta = joint.sample((100,)).float()
    w_mu, w_sigma, _ = bnn_ale._split(theta)
    mu_out = w_mu[:, N_HIDDEN:].numpy()
    sigma_out = w_sigma[:, N_HIDDEN:].numpy()
    assert not np.allclose(mu_out, sigma_out)


@pytest.mark.parametrize("N,M", [(1, 1), (3, 7), (10, 5)])
def test_forward_shape(N, M):
    bnn_ale = _make_bnn_chi_ale()
    theta = _sample_theta(bnn_ale, N)
    x = torch.randn(M, _D_X)
    with torch.no_grad():
        out = bnn_ale.forward(theta, x)
    assert out.shape == (N, M)


@pytest.mark.parametrize("N", [1, 5, 10])
def test_simple_forward_shape(N):
    bnn_ale = _make_bnn_chi_ale()
    theta = _sample_theta(bnn_ale, N)
    x = torch.randn(N, _D_X)
    with torch.no_grad():
        out = bnn_ale.simple_forward(theta, x)
    assert out.shape == (N,)


def test_forward_matches_simple_forward():
    """forward(theta[i], x[j]) must equal simple_forward(theta[i:i+1], x[j:j+1])."""
    N, M = 3, 4
    bnn_ale = _make_bnn_chi_ale()
    theta = _sample_theta(bnn_ale, N)
    x = torch.randn(M, _D_X)

    with torch.no_grad():
        out_batch = bnn_ale.forward(theta, x).numpy()

    for i in range(N):
        for j in range(M):
            with torch.no_grad():
                ref = bnn_ale.simple_forward(
                    theta[i : i + 1], x[j : j + 1]
                ).item()
            np.testing.assert_allclose(
                out_batch[i, j], ref, rtol=1e-4, atol=1e-5
            )
