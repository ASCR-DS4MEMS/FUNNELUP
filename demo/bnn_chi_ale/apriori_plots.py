"""
A priori plots for BNN_CHI_ALE.

Samples the full 1523-dim joint posterior (shared hidden weights, independent
mu/sigma output layers, scalar aleatoric shift w_ale) and shows:

  - Hex parity: true chi vs mean prediction
    (E[w_ale] = 0 so the mean equals the pure mu-head mean)
  - Conditional mean with 5-95% total credible band
  - Total std  sqrt(epi^2 + ale^2)  -- std of full BNN_CHI_ALE samples
  - Epistemic std  -- std of samples with w_ale forced to 0
  - Aleatoric std  -- mean over samples of softplus(sigma_head(w_sigma, x)) / scale
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from funnelup.functions.bnn_chi import (
    _OTPT_SCALE,
    inv_scale_input,
    inv_scale_output_lrm,
)
from funnelup.functions.bnn_chi_ale import BNN_CHI_ALE
from funnelup.utils.conditional_average import conditional_average

# -- configuration
POSTERIOR_PATH = os.path.join(
    os.path.dirname(__file__),
    " .. ".strip(),
    " .. ".strip(),
    "bnn_utils",
    "bestLRM10D_posterior.npz",
)
DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    " .. ".strip(),
    " .. ".strip(),
    "bnn_utils",
    "Scaled_March16_KmeansOutput_AllCase_lrmScale_10D.npz",
)
FIGURE_DIR = os.path.join(os.path.dirname(__file__), "figures")

N_WEIGHT_SAMPLES = 200
SUBSAMPLE = 10
NBIN = 250
PERCENTILES = [5, 95]

FEATURES = [
    ("FC", 0),
    ("FCvar", 1),
    ("ChicF", 2),
    ("FD", 9),
]


def main() -> None:
    os.makedirs(FIGURE_DIR, exist_ok=True)

    # -- load data
    print("Loading data ...")
    ds = np.load(DATA_PATH)
    x_scaled = ds["Xtest"][::SUBSAMPLE].astype(np.float32)
    y_scaled = ds["Ytest"][::SUBSAMPLE, 0].astype(np.float32)
    M = x_scaled.shape[0]
    print(f"  {M} test points after subsampling.")
    x_physical = inv_scale_input(x_scaled)
    y_physical = inv_scale_output_lrm(y_scaled, x_scaled)

    # -- load BNN_CHI_ALE and sample joint parameters
    print("Loading BNN_CHI_ALE ...")
    bnn_ale = BNN_CHI_ALE.from_file(POSTERIOR_PATH)
    joint = bnn_ale.make_joint_posterior()

    print(f"Sampling {N_WEIGHT_SAMPLES} joint parameter vectors ...")
    with torch.no_grad():
        theta = joint.sample((N_WEIGHT_SAMPLES,)).float()  # (N, 1523)

    x_t = torch.from_numpy(x_scaled)

    # Total predictions: mu(w_mu, x) + w_ale * sigma(w_sigma, x)
    print(f"Evaluating {N_WEIGHT_SAMPLES} samples on {M} points ...")
    with torch.no_grad():
        preds_total = bnn_ale.forward(theta, x_t).numpy()  # (N, M)

    # Epistemic-only predictions: set w_ale = 0
    theta_epi = theta.clone()
    theta_epi[:, -1] = 0.0
    with torch.no_grad():
        preds_epi = bnn_ale.forward(theta_epi, x_t).numpy()  # (N, M)

    # Aleatoric std profile: mean over samples of sigma(w_sigma_i, x)
    w_mu, w_sigma, _ = bnn_ale._split(theta)
    with torch.no_grad():
        sigma_raw = bnn_ale.bnn_sigma.forward(w_sigma, x_t).numpy()  # (N, M)
    sigma_phys = np.log1p(np.exp(np.clip(sigma_raw, -30, 30))) / float(
        _OTPT_SCALE
    )
    aleat_mean = sigma_phys.mean(axis=0)  # (M,) -- mean aleatoric std profile

    preds_mean = preds_total.mean(axis=0)  # (M,)
    std_total = preds_total.std(axis=0)  # (M,)
    std_epi = preds_epi.std(axis=0)  # (M,)

    # -- parity plot
    print("Generating hex parity plot ...")
    vmin = min(y_physical.min(), preds_mean.min())
    vmax = max(y_physical.max(), preds_mean.max())
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axline((0, 0), slope=1, color="k", lw=1.5, ls="--", label="y = x")
    hb = ax.hexbin(
        y_physical,
        preds_mean,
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
    fname = os.path.join(FIGURE_DIR, "hexscatter_bnn_chi_ale.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    # -- conditional average plots
    for feat_name, col in FEATURES:
        cond_var = x_physical[:, col]
        xb, yb_data = conditional_average(cond_var, y_physical, NBIN)
        _, yb_mean = conditional_average(cond_var, preds_mean, NBIN)

        sample_cond_means = np.stack(
            [
                conditional_average(cond_var, preds_total[i], NBIN)[1]
                for i in range(N_WEIGHT_SAMPLES)
            ]
        )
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
            label=f"{PERCENTILES[0]}-{PERCENTILES[1]}% total band",
        )
        ax.set_xlabel(feat_name)
        ax.set_ylabel(r"$\widetilde{\chi}_{\rm SFS}$")
        ax.set_title(f"Conditional mean | {feat_name}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(
            os.path.join(
                FIGURE_DIR, f"condmean_credible_{feat_name.lower()}.pdf"
            )
        )
        plt.close(fig)
        print(f"  Saved condmean_credible_{feat_name.lower()}.pdf")

        _, yb_std_total = conditional_average(cond_var, std_total, NBIN)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xb, yb_std_total, "m-", lw=1.5)
        ax.set_xlabel(feat_name)
        ax.set_ylabel(r"Total std $\widetilde{\chi}_{\rm SFS}$")
        ax.set_title(f"Conditional total std (epi + ale) | {feat_name}")
        fig.tight_layout()
        fig.savefig(
            os.path.join(FIGURE_DIR, f"std_total_{feat_name.lower()}.pdf")
        )
        plt.close(fig)
        print(f"  Saved std_total_{feat_name.lower()}.pdf")

        _, yb_std_epi = conditional_average(cond_var, std_epi, NBIN)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xb, yb_std_epi, "r-", lw=1.5)
        ax.set_xlabel(feat_name)
        ax.set_ylabel(r"Epistemic std $\widetilde{\chi}_{\rm SFS}$")
        ax.set_title(f"Conditional epistemic std | {feat_name}")
        fig.tight_layout()
        fig.savefig(
            os.path.join(FIGURE_DIR, f"std_epi_{feat_name.lower()}.pdf")
        )
        plt.close(fig)
        print(f"  Saved std_epi_{feat_name.lower()}.pdf")

        _, yb_std_ale = conditional_average(cond_var, aleat_mean, NBIN)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xb, yb_std_ale, "g-", lw=1.5)
        ax.set_xlabel(feat_name)
        ax.set_ylabel(r"Aleatoric std $\widetilde{\chi}_{\rm SFS}$")
        ax.set_title(f"Conditional aleatoric std | {feat_name}")
        fig.tight_layout()
        fig.savefig(
            os.path.join(FIGURE_DIR, f"std_ale_{feat_name.lower()}.pdf")
        )
        plt.close(fig)
        print(f"  Saved std_ale_{feat_name.lower()}.pdf")

    print("Done.")


if __name__ == "__main__":
    main()
