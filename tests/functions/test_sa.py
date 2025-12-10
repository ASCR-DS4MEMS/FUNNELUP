import torch

from gonue.functions.sa import SpalartAllmaras_RHS


def test_batched():
    M = 3
    N = 2

    states = torch.randn(M, 6)
    params = torch.randn(N, 5)

    states_mn = states.unsqueeze(1).expand(M, N, 6).reshape(M * N, 6)
    params_mn = params.unsqueeze(0).expand(M, N, 5).reshape(M * N, 5)
    model = SpalartAllmaras_RHS(Re_tau_round=5200)
    out_mn = model.simple_forward(states_mn, params_mn)

    for idx in range(M * N):
        i = idx // N
        j = idx % N
        out_ind = model.simple_forward(
            states[i].unsqueeze(0), params[j].unsqueeze(0)
        )
        assert torch.allclose(
            out_mn[idx], out_ind, atol=1e-12
        ), f"Mismatch at state {i}, param {j}"


if __name__ == "__main__":
    test_batched()
