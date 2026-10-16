import numpy as np
import pytest
import torch

from funnelup.functions.bnn_chi import (
    _OTPT_SCALE,
    BNN_CHI,
    BNN_CHI_Physical,
    _n_weights,
)
from funnelup.functions.bnn_chi_fluctuation import BNN_CHI_Fluctuation

D_X, D_H, N_H, D_Y = 10, 4, 2, 1
N_W = _n_weights(D_X, D_H, N_H, D_Y)


def _make_bnn(seed=0):
    torch.manual_seed(seed)
    return BNN_CHI(
        D_X=D_X,
        D_H=D_H,
        N_H=N_H,
        D_Y=D_Y,
        posterior_mu=torch.randn(N_W),
        posterior_sigma=torch.rand(N_W) + 0.1,
    )


def _make_fluctuation_rhs(physical=False, seed=0):
    bnn = _make_bnn(seed)
    rhs = BNN_CHI_Physical(bnn) if physical else bnn
    return BNN_CHI_Fluctuation(rhs), bnn


@pytest.mark.parametrize("physical", [False, True])
def test_standardize_round_trip(physical):
    fluct, _ = _make_fluctuation_rhs(physical)
    w = torch.randn(7, N_W)
    w_back = fluct.unstandardize(fluct.standardize(w))
    assert torch.allclose(w, w_back, atol=1e-6)


@pytest.mark.parametrize("physical", [False, True])
def test_forward_shape(physical):
    fluct, _ = _make_fluctuation_rhs(physical)
    v = torch.randn(7, N_W)
    x = torch.randn(11, D_X)
    assert fluct(v, x).shape == (7, 11)


@pytest.mark.parametrize("physical", [False, True])
def test_zero_fluctuation_gives_mean_output(physical):
    """v = 0 must reproduce the mean prediction exactly: fluctuation = 0."""
    fluct, _ = _make_fluctuation_rhs(physical)
    v = torch.zeros(3, N_W)
    x = torch.randn(11, D_X)
    assert torch.allclose(fluct(v, x), torch.zeros(3, 11), atol=1e-6)


def test_forward_matches_definition_scaled():
    """forward(v, x) == bnn(mu + sigma * v, x) - bnn(mu, x)."""
    fluct, bnn = _make_fluctuation_rhs(physical=False)
    mu, sigma = bnn.posterior_mu, bnn.posterior_sigma
    v = torch.randn(7, N_W)
    x = torch.randn(11, D_X)
    expected = bnn(mu + sigma * v, x) - bnn(mu.unsqueeze(0), x)
    assert torch.allclose(fluct(v, x), expected, atol=1e-6)


def test_forward_matches_definition_physical():
    """forward(v, x) == phys(mu + sigma * v, x) - phys(mu, x)."""
    fluct, bnn = _make_fluctuation_rhs(physical=True)
    phys = BNN_CHI_Physical(bnn)
    mu, sigma = bnn.posterior_mu, bnn.posterior_sigma
    v = torch.randn(7, N_W)
    x = torch.randn(11, D_X)
    expected = phys(mu + sigma * v, x) - phys(mu.unsqueeze(0), x)
    assert torch.allclose(fluct(v, x), expected, atol=1e-6)


def test_physical_is_scaled_over_otpt_scale():
    """lrm(x) cancels in the fluctuation: physical == scaled / OTPT_SCALE."""
    fluct_scaled, _ = _make_fluctuation_rhs(physical=False)
    fluct_phys, _ = _make_fluctuation_rhs(physical=True)
    v = torch.randn(7, N_W)
    x = torch.randn(11, D_X)
    assert torch.allclose(
        fluct_phys(v, x),
        fluct_scaled(v, x) / float(_OTPT_SCALE),
        atol=1e-5,
    )


@pytest.mark.parametrize("physical", [False, True])
def test_simple_forward_matches_forward_diagonal(physical):
    fluct, _ = _make_fluctuation_rhs(physical)
    v = torch.randn(4, N_W)
    x = torch.randn(4, D_X)
    batched = fluct(v, x)  # (4, 4)
    paired = fluct.simple_forward(v, x)  # (4,)
    assert torch.allclose(paired, torch.diagonal(batched), atol=1e-6)


@pytest.mark.parametrize("physical", [False, True])
def test_gradient_flows_through_standardized_weights(physical):
    fluct, _ = _make_fluctuation_rhs(physical)
    v = torch.randn(3, N_W, requires_grad=True)
    x = torch.randn(6, D_X)
    fluct(v, x).pow(2).sum().backward()
    assert v.grad is not None
    assert np.all(np.isfinite(v.grad.numpy()))
