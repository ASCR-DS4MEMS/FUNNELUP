"""
Active subspace computation for the BNN_CHI_ALE joint parameter space.

Computes one active subspace per scalarization (MEAN, RMS, MSE, MSE_INV, KL).

The gradient of the scalarized output w.r.t. the full 1523-dim parameter vector
"""

import os

import numpy as np
import torch

from funnelup.functions.bnn_chi import inv_scale_output_lrm
from funnelup.functions.bnn_chi_ale import BNN_CHI_ALE
from funnelup.utils.active_subspace import (
    Scalarization,
    compute_active_subspace_gradients,
)

POSTERIOR_PATH = os.path.join(
    os.path.dirname(__file__),
    " .. ".strip(),
    " .. ".strip(),
    " .. ".strip(),
    "bnn_utils",
    "bestLRM10D_posterior.npz",
)
DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    " .. ".strip(),
    " .. ".strip(),
    " .. ".strip(),
    "bnn_utils",
    "Scaled_March16_KmeansOutput_AllCase_lrmScale_10D.npz",
)
LOG_FOLDER = os.path.join(os.path.dirname(__file__), "train_log")

N_AS = 1
N_SAMPLES = 500
N_INPUT_BATCH = 500

SCALARIZATIONS = [
    Scalarization.MEAN,
    Scalarization.RMS,
    Scalarization.MSE,
    Scalarization.MSE_INV,
    Scalarization.KL,
]

_REQUIRES_Y_TRUE = {Scalarization.MSE, Scalarization.MSE_INV, Scalarization.KL}


def main() -> None:
    os.makedirs(LOG_FOLDER, exist_ok=True)

    print("Loading BNN_CHI_ALE posterior ...")
    bnn_ale = BNN_CHI_ALE.from_file(POSTERIOR_PATH)
    joint = bnn_ale.make_joint_posterior()
    mu = joint.base_dist.loc.numpy()  # (1523,)

    print("Loading input data ...")
    ds = np.load(DATA_PATH)
    x_np = ds["Xtrain"][:N_INPUT_BATCH].astype(np.float32)
    x_batch = torch.from_numpy(x_np)

    # Physical chi_SFS labels for supervised scalarizations
    y_phys = inv_scale_output_lrm(
        ds["Ytrain"][:N_INPUT_BATCH, 0].astype(np.float32), x_np
    )
    y_true_t = torch.from_numpy(y_phys)

    print(f"Sampling {N_SAMPLES} joint parameter vectors ...")
    with torch.no_grad():
        w_samples = joint.sample((N_SAMPLES,)).float()  # (N_SAMPLES, 1523)

    for scal in SCALARIZATIONS:
        print(f"\n-- {scal.name} " + "-" * 50)
        y_t = y_true_t if scal in _REQUIRES_Y_TRUE else None

        print("  Computing gradient matrix ...")
        G = compute_active_subspace_gradients(
            bnn_ale, w_samples, x_batch, scal, y_true=y_t
        )  # (N_SAMPLES, 1523)

        print("  Eigendecomposition ...")
        C = (G.T @ G) / len(G)
        eigenvalues, eigenvectors = np.linalg.eigh(C)
        eigenvalues = eigenvalues[::-1].copy()
        eigenvectors = eigenvectors[:, ::-1].copy()
        W = eigenvectors[:, :N_AS]  # (1523, N_AS)

        out_path = os.path.join(LOG_FOLDER, f"active_subspace_{scal.name}.npz")
        np.savez(out_path, W=W, eigenvalues=eigenvalues, mu=mu)
        print(f"  Saved -> {out_path}")
        print(f"  Top eigenvalues: {eigenvalues[:5]}")

    print("\nDone.")


if __name__ == "__main__":
    main()
