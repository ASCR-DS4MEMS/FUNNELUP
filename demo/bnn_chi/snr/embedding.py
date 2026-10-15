"""
SNR embedding for the BNN weight space.

Identifies the single weight or bias with the highest signal-to-noise ratio
(SNR = |mu| / sigma) and stores its index.  During inference, only that
parameter is sampled from its posterior; all others are fixed at their
posterior mean.

No training loop -- this is a one-shot analytical computation.

Output: LOG_FOLDER/snr_embedding.npz
    i_max:  ()        index of the max-SNR weight in the 1501-vector
    snr:    (1501,)   SNR value for every weight
    mu:     (1501,)   posterior mean
    sigma:  (1501,)   posterior std
"""

import os

import numpy as np

from funnelup.functions.bnn_chi import BNN_CHI, _n_weights

# ── configuration ─────────────────────────────────────────────────────────────
POSTERIOR_PATH = os.path.join(
    os.path.dirname(__file__),
    " .. ".strip(),
    " .. ".strip(),
    " .. ".strip(),
    "bnn_utils",
    "bestLRM10D_posterior.npz",
)
LOG_FOLDER = os.path.join(os.path.dirname(__file__), "train_log")

D_X, D_H, N_H, D_Y = 10, 20, 4, 1


def _bias_mask():
    """Boolean mask: True at bias positions in the 1501-weight vector."""
    n = _n_weights(D_X, D_H, N_H, D_Y)
    mask = np.zeros(n, dtype=bool)
    pos = 0
    pos += D_X * D_H
    mask[pos : pos + D_H] = True
    pos += D_H
    for _ in range(N_H - 1):
        pos += D_H * D_H
        mask[pos : pos + D_H] = True
        pos += D_H
    pos += D_H * D_Y
    mask[pos : pos + D_Y] = True
    return mask


def main() -> None:
    os.makedirs(LOG_FOLDER, exist_ok=True)

    print("Loading BNN posterior ...")
    bnn = BNN_CHI.from_file(POSTERIOR_PATH)
    mu = bnn.posterior_mu.numpy()  # (1501,)
    sigma = bnn.posterior_sigma.numpy()  # (1501,)

    snr = np.abs(mu) / (sigma + 1e-8)  # (1501,)
    i_max = int(np.argmax(snr))

    bias_mask = _bias_mask()
    kind = "bias" if bias_mask[i_max] else "kernel weight"
    print(f"  Max SNR index : {i_max}  ({kind})")
    print(f"  SNR value     : {snr[i_max]:.4f}")
    print(f"  mu[i_max]     : {mu[i_max]:.6f}")
    print(f"  sigma[i_max]  : {sigma[i_max]:.6f}")
    print(f"  SNR range     : [{snr.min():.4f}, {snr.max():.4f}]")

    out_path = os.path.join(LOG_FOLDER, "snr_embedding.npz")
    np.savez(out_path, i_max=i_max, snr=snr, mu=mu, sigma=sigma)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
