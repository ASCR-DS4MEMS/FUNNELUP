"""
Active subspace computation for the BNN weight space.

Computes one active subspace per scalarization (MEAN, RMS, MSE, MSE_INV, KL).
Each result is saved as a separate .npz file so post_process.py can loop over
all of them.

Output per scalarization: LOG_FOLDER/active_subspace_{SCAL_NAME}.npz
    W:           (N_weights, N_AS)  active directions (columns = eigenvectors)
    eigenvalues: (N_weights,)       in descending order
    mu:          (N_weights,)       posterior mean (needed for post-processing)
"""

import os

import numpy as np
import torch

from funnelup.functions.bnn_chi import (
    BNN_CHI,
    BNN_CHI_Physical,
    inv_scale_output_lrm,
)
from funnelup.utils.active_subspace import (
    Scalarization,
    compute_active_subspace_gradients,
)

# ── configuration ─────────────────────────────────────────────────────────────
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

N_AS = 1  # number of active variables to retain
N_SAMPLES = 500  # weight samples used to build the gradient matrix
N_INPUT_BATCH = 500  # input points used for scalarization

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

    print("Loading BNN posterior ...")
    bnn = BNN_CHI.from_file(POSTERIOR_PATH)
    bnn_physical = BNN_CHI_Physical(bnn)
    mu = bnn.posterior_mu.numpy()  # (N_weights,)

    print("Loading input data ...")
    ds = np.load(DATA_PATH)
    x_np = ds["Xtrain"][:N_INPUT_BATCH].astype(np.float32)
    x_batch = torch.from_numpy(x_np)

    # Physical chi_SFS labels for MSE / MSE_INV / KL scalarizations
    y_phys = inv_scale_output_lrm(
        ds["Ytrain"][:N_INPUT_BATCH, 0].astype(np.float32), x_np
    )
    y_true_t = torch.from_numpy(y_phys)

    print(f"Sampling {N_SAMPLES} weight vectors ...")
    w_samples = bnn.sample_weights(N_SAMPLES)  # (N_SAMPLES, 1501)

    for scal in SCALARIZATIONS:
        print(
            f"\n── {scal.name} ─────────────────────────────────────────────"
        )
        y_t = y_true_t if scal in _REQUIRES_Y_TRUE else None

        print(f"  Computing gradient matrix ...")
        G = compute_active_subspace_gradients(
            bnn_physical, w_samples, x_batch, scal, y_true=y_t
        )  # (N_SAMPLES, N_weights)

        print("  Eigendecomposition ...")
        C = (G.T @ G) / len(G)
        eigenvalues, eigenvectors = np.linalg.eigh(C)
        eigenvalues = eigenvalues[::-1].copy()
        eigenvectors = eigenvectors[:, ::-1].copy()
        W = eigenvectors[:, :N_AS]  # (N_weights, N_AS)

        out_path = os.path.join(LOG_FOLDER, f"active_subspace_{scal.name}.npz")
        np.savez(out_path, W=W, eigenvalues=eigenvalues, mu=mu)
        print(f"  Saved -> {out_path}")
        print(f"  Top eigenvalues: {eigenvalues[:5]}")

    print("\nDone.")


if __name__ == "__main__":
    main()
