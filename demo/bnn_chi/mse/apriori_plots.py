"""
Conditional average plots for the epistemic BNN (bnn_chi).

Reproduces EAAI condmean_credible_* and std_epi_confidence_* figures
The conditional plots seem to be off by 2x but for the embedding demo it is ok
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from funnelup.functions.bnn_chi import (
    _OTPT_SCALE,
    BNN_CHI,
    inv_scale_input,
    inv_scale_output_lrm,
)
from funnelup.utils.conditional_average import conditional_average

# -- configuration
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
FIGURE_DIR = os.path.join(os.path.dirname(__file__), "figures")

N_WEIGHT_SAMPLES = 200  # number of weight samples
SUBSAMPLE = 10  # use every k-th test point (matches mluqprop --lean)
NBIN = 250  # number of conditional average bins (matches mluqprop --lean)
PERCENTILES = [5, 95]

# Feature names and column indices for conditional plots
FEATURES = [
    ("FC", 0),
    ("FCvar", 1),
    ("ChicF", 2),
    ("FD", 9),
]


def plot_hex_parity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    figure_dir: str,
    filename: str = "hexscatter_bnn_chi.pdf",
) -> None:
    """Hex-bin parity plot of true vs. predicted chi_SFS (physical space).

    Parameters
    ----------
    y_true:
        Ground-truth physical chi_SFS values, shape (M,).
    y_pred:
        BNN predictive-mean physical chi_SFS values, shape (M,).
    figure_dir:
        Directory where the figure is saved.
    filename:
        Output filename (PDF).
    """
    vmin = min(y_true.min(), y_pred.min())
    vmax = max(y_true.max(), y_pred.max())

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axline((0, 0), slope=1, color="k", lw=1.5, ls="--", label="y = x")
    hb = ax.hexbin(
        y_true,
        y_pred,
        bins="log",
        cmap="binary",
        mincnt=1,
        extent=[vmin, vmax, vmin, vmax],
    )
    fig.colorbar(hb, ax=ax, label=r"$\log_{10}(N)$")
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_xlabel(r"True $\widetilde{\chi}_{\rm SFS}$")
    ax.set_ylabel(r"Predicted $\widetilde{\chi}_{\rm SFS}$")
    ax.set_aspect("equal")
    fig.tight_layout()
    fname = os.path.join(figure_dir, filename)
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


def main() -> None:
    os.makedirs(FIGURE_DIR, exist_ok=True)

    # -- load data
    print("Loading data ...")
    ds = np.load(DATA_PATH)
    x_scaled = ds["Xtest"][::SUBSAMPLE].astype(
        np.float32
    )  # (M, 10) already scaled
    y_scaled = ds["Ytest"][::SUBSAMPLE, 0].astype(
        np.float32
    )  # (M,) already scaled
    M = x_scaled.shape[0]
    print(f"  {M} test points after subsampling.")

    x_physical = inv_scale_input(x_scaled)  # (M, 10)
    y_physical = inv_scale_output_lrm(y_scaled, x_scaled)  # (M,)

    # -- load model and sample weights
    print("Loading BNN posterior")
    import torch

    _data = np.load(POSTERIOR_PATH)
    bnn = BNN_CHI.from_file(POSTERIOR_PATH)
    bnn_sigma = BNN_CHI(
        D_X=10,
        D_H=20,
        N_H=4,
        D_Y=1,
        posterior_mu=torch.from_numpy(
            _data["w_mean_sigma"].astype(np.float32)
        ),
        posterior_sigma=torch.from_numpy(
            _data["w_std_sigma"].astype(np.float32)
        ),
    )
    w_samples = bnn.sample_weights(N_WEIGHT_SAMPLES)  # (N, 1501)
    w_sigma_samples = bnn_sigma.sample_weights(N_WEIGHT_SAMPLES)  # (N, 1501)

    # -- evaluate predictions
    print(f"Evaluating {N_WEIGHT_SAMPLES} weight samples on {M} points ...")
    x_t = torch.from_numpy(x_scaled)
    with torch.no_grad():
        preds_scaled = bnn.forward(w_samples, x_t).numpy()  # (N, M)
        sigma_raw = bnn_sigma.forward(w_sigma_samples, x_t).numpy()  # (N, M)

    # inverse-scale each epistemic sample to physical space
    preds_physical = np.stack(
        [
            inv_scale_output_lrm(preds_scaled[i], x_scaled)
            for i in range(N_WEIGHT_SAMPLES)
        ]
    )  # (N, M)

    aleat_physical = (
        np.log1p(np.exp(np.clip(sigma_raw, -30, 30))) / _OTPT_SCALE
    )  # (N, M)

    preds_mean = preds_physical.mean(axis=0)  # (M,)
    preds_std = preds_physical.std(axis=0)  # (M,)
    preds_ptile = np.percentile(preds_physical, PERCENTILES, axis=0)  # (2, M)
    aleat_mean = aleat_physical.mean(axis=0)  # (M,)

    # -- parity plot
    print("Generating hex parity plot")
    plot_hex_parity(y_physical, preds_mean, FIGURE_DIR)

    # -- conditional average plots
    for feat_name, col in FEATURES:
        cond_var = x_physical[:, col]

        # reference data
        xb, yb_data = conditional_average(cond_var, y_physical, NBIN)

        # prediction mean
        _, yb_mean = conditional_average(cond_var, preds_mean, NBIN)

        # epistemic percentile bands (average each sample, then take percentiles)
        sample_cond_means = np.stack(
            [
                conditional_average(cond_var, preds_physical[i], NBIN)[1]
                for i in range(N_WEIGHT_SAMPLES)
            ]
        )  # (N, nbin)
        yb_lo = np.percentile(sample_cond_means, PERCENTILES[0], axis=0)
        yb_hi = np.percentile(sample_cond_means, PERCENTILES[1], axis=0)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xb, yb_data, "k-", lw=1.5, label="Data")
        ax.plot(xb, yb_mean, "b-", lw=1.5, label="BNN mean")
        ax.fill_between(
            xb,
            yb_lo,
            yb_hi,
            alpha=0.3,
            color="b",
            label=f"{PERCENTILES[0]}–{PERCENTILES[1]}% band",
        )
        ax.set_xlabel(feat_name)
        ax.set_ylabel(r"$\widetilde{\chi}_{\rm SFS} / \chi_{\rm lam}$")
        ax.set_title(f"Conditional mean | {feat_name}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fname = os.path.join(
            FIGURE_DIR, f"condmean_credible_{feat_name.lower()}.pdf"
        )
        fig.savefig(fname)
        plt.close(fig)
        print(f"  Saved {fname}")

        # -- epistemic std conditional plot
        _, yb_std = conditional_average(cond_var, preds_std, NBIN)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xb, yb_std, "r-", lw=1.5)
        ax.set_xlabel(feat_name)
        ax.set_ylabel(r"Epistemic std $\widetilde{\chi}_{\rm SFS}$")
        ax.set_title(f"Conditional epistemic std | {feat_name}")
        fig.tight_layout()
        fname = os.path.join(
            FIGURE_DIR, f"std_epi_confidence_{feat_name.lower()}.pdf"
        )
        fig.savefig(fname)
        plt.close(fig)
        print(f"  Saved {fname}")

        # -- aleatoric std conditional plot
        _, yb_aleat = conditional_average(cond_var, aleat_mean, NBIN)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xb, yb_aleat, "g-", lw=1.5)
        ax.set_xlabel(feat_name)
        ax.set_ylabel(r"Aleatoric std $\widetilde{\chi}_{\rm SFS}$")
        ax.set_title(f"Conditional aleatoric std | {feat_name}")
        fig.tight_layout()
        fname = os.path.join(
            FIGURE_DIR, f"std_ale_confidence_{feat_name.lower()}.pdf"
        )
        fig.savefig(fname)
        plt.close(fig)
        print(f"  Saved {fname}")

    print("Done.")


if __name__ == "__main__":
    main()
