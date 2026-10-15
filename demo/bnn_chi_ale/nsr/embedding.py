"""
NSR embedding for the BNN_CHI_ALE joint parameter space.

Identifies the single parameter with the highest noise-to-signal ratio
(NSR = sigma / |mu|) in the 1523-dimensional joint posterior and stores
its index.  During inference only that parameter is sampled from its
posterior; all others are fixed at the joint posterior mean.

w_ale (position 1522) has mu=0, so its NSR = sigma / (|0| + eps) is very
large and will typically be selected as the max-NSR parameter.  This is
physically meaningful: w_ale is the most uncertain parameter relative to
its signal and drives the spatially-correlated aleatoric shift across the
entire field.

No training loop -- one-shot analytical computation.

Output: LOG_FOLDER/nsr_embedding.npz
    i_max:  ()        index of the max-NSR parameter in 0..1522
    nsr:    (1523,)   NSR value for every parameter
    mu:     (1523,)   joint posterior mean
    sigma:  (1523,)   joint posterior std
"""

import os

import numpy as np

from funnelup.functions.bnn_chi_ale import BNN_CHI_ALE, N_HIDDEN, N_OUTPUT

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

    nsr = sigma / (np.abs(mu) + 1e-8)  # (1523,)
    i_max = int(np.argmax(nsr))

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

    if i_max == 1522:
        kind = "w_ale"
    elif i_max in bias_positions:
        kind = "bias"
    else:
        kind = "kernel"

    print(f"  Max NSR index : {i_max}  ({kind})")
    print(f"  NSR value     : {nsr[i_max]:.4e}")
    print(f"  mu[i_max]     : {mu[i_max]:.6f}")
    print(f"  sigma[i_max]  : {sigma[i_max]:.6f}")
    print(f"  NSR range     : [{nsr.min():.4f}, {nsr.max():.4e}]")
    print(f"  NSR of w_ale  : {nsr[1522]:.4e}  (mu=0 by construction)")

    out_path = os.path.join(LOG_FOLDER, "nsr_embedding.npz")
    np.savez(out_path, i_max=i_max, nsr=nsr, mu=mu, sigma=sigma)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
