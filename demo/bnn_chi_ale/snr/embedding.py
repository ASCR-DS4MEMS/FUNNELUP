"""
SNR embedding for the BNN_CHI_ALE joint parameter space.

Identifies the single parameter with the highest signal-to-noise ratio
(SNR = |mu| / sigma) in the 1523-dimensional joint posterior and stores
its index.  During inference only that parameter is sampled from its
posterior; all others are fixed at the joint posterior mean.

Note: w_ale (position 1522) has SNR = |0| / 1 = 0 by construction
(its prior mean is 0) and will not be selected.

No training loop -- one-shot analytical computation.

Output: LOG_FOLDER/snr_embedding.npz
    i_max:  ()        index of the max-SNR parameter
    snr:    (1523,)   SNR value for every parameter
    mu:     (1523,)   joint posterior mean
    sigma:  (1523,)   joint posterior std
"""

import os

import numpy as np

from funnelup.functions.bnn_chi_ale import BNN_CHI_ALE

POSTERIOR_PATH = os.path.join(
    os.path.dirname(__file__),
    " .. ".strip(),
    " .. ".strip(),
    " .. ".strip(),
    "bnn_utils",
    "bestLRM10D_posterior.npz",
)
LOG_FOLDER = os.path.join(os.path.dirname(__file__), "train_log")


def main() -> None:
    os.makedirs(LOG_FOLDER, exist_ok=True)

    print("Loading BNN_CHI_ALE posterior ...")
    bnn_ale = BNN_CHI_ALE.from_file(POSTERIOR_PATH)
    joint = bnn_ale.make_joint_posterior()
    mu = joint.base_dist.loc.numpy()  # (1523,)
    sigma = joint.base_dist.scale.numpy()  # (1523,)

    snr = np.abs(mu) / (sigma + 1e-8)  # (1523,)
    i_max = int(np.argmax(snr))

    kind = (
        "w_ale" if i_max == 1522 else ("bias" if _is_bias(i_max) else "kernel")
    )
    print(f"  Max SNR index : {i_max}  ({kind})")
    print(f"  SNR value     : {snr[i_max]:.4f}")
    print(f"  mu[i_max]     : {mu[i_max]:.6f}")
    print(f"  sigma[i_max]  : {sigma[i_max]:.6f}")
    print(f"  SNR range     : [{snr.min():.4f}, {snr.max():.4f}]")
    print(f"  SNR of w_ale  : {snr[1522]:.4f}  (always 0 -- mean=0)")

    out_path = os.path.join(LOG_FOLDER, "snr_embedding.npz")
    np.savez(out_path, i_max=i_max, snr=snr, mu=mu, sigma=sigma)
    print(f"Saved -> {out_path}")


def _is_bias(idx):
    """True if position idx in the 1523-dim vector is a bias."""
    import numpy as np

    from funnelup.functions.bnn_chi_ale import N_HIDDEN, N_OUTPUT

    D_X, D_H, N_H = 10, 20, 4
    bias_positions = set()
    pos = 0
    pos += D_X * D_H
    bias_positions.update(range(pos, pos + D_H))
    pos += D_H
    for _ in range(N_H - 1):
        pos += D_H * D_H
        bias_positions.update(range(pos, pos + D_H))
        pos += D_H
    bias_positions.add(N_HIDDEN + D_H)
    bias_positions.add(N_HIDDEN + N_OUTPUT + D_H)
    return idx in bias_positions


if __name__ == "__main__":
    main()
