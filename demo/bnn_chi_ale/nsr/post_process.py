"""
Post-processing for the NSR BNN_CHI_ALE embedding.

Compares chi_SFS predictions from the full 1523-dim joint posterior against
predictions where only the max-NSR parameter (excluding w_ale) is sampled
and all others are fixed at the joint posterior mean.

Run from demo/bnn_chi_ale/nsr/:
    python post_process.py [--log_folder train_log]

Requires:
    train_log/nsr_embedding.npz   -- output of embedding.py
    ../../../bnn_utils/bestLRM10D_posterior.npz
    ../../../bnn_utils/Scaled_March16_KmeansOutput_AllCase_lrmScale_10D.npz
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from funnelup.functions.bnn_chi import inv_scale_input
from funnelup.functions.bnn_chi_ale import (
    BNN_CHI_ALE,
    N_HIDDEN,
    N_OUTPUT,
    N_PARAMS,
)
from funnelup.utils.conditional_average import conditional_average

_DEMO_DIR = os.path.dirname(__file__)

POSTERIOR_PATH = os.path.join(
    _DEMO_DIR,
    " .. ".strip(),
    " .. ".strip(),
    " .. ".strip(),
    "bnn_utils",
    "bestLRM10D_posterior.npz",
)
DATA_PATH = os.path.join(
    _DEMO_DIR,
    " .. ".strip(),
    " .. ".strip(),
    " .. ".strip(),
    "bnn_utils",
    "Scaled_March16_KmeansOutput_AllCase_lrmScale_10D.npz",
)

N_WEIGHT_SAMPLES = 200
SUBSAMPLE = 10
NBIN = 250

FEATURES = [("FC", 0), ("FCvar", 1), ("ChicF", 2), ("FD", 9)]


# -- embedding loading


def load_nsr_embedding(log_folder):
    data = np.load(os.path.join(log_folder, "nsr_embedding.npz"))
    i_max = int(data["i_max"])
    mu = data["mu"].astype(np.float32)
    sigma = data["sigma"].astype(np.float32)
    nsr = data["nsr"].astype(np.float32)
    kind = "w_ale" if i_max == 1522 else "BNN weight"
    print(f"  Max-NSR index: {i_max}  ({kind})  NSR={nsr[i_max]:.4e}")
    return i_max, mu, sigma, nsr


# -- weight sampling


def _make_nsr_samples(mu, sigma, i_max, n_samples):
    """N parameter vectors where only position i_max is sampled; all others = mu."""
    w = np.tile(mu, (n_samples, 1))
    w[:, i_max] = mu[i_max] + np.random.randn(n_samples) * sigma[i_max]
    return w.astype(np.float32)


# -- prediction helper


def _preds_physical(bnn_ale, x_scaled, theta):
    x_t = torch.from_numpy(x_scaled)
    with torch.no_grad():
        return bnn_ale.forward(theta, x_t).numpy()


# -- weight-space helpers


def _make_masks():
    bias_mask = np.zeros(N_PARAMS, dtype=bool)
    ale_mask = np.zeros(N_PARAMS, dtype=bool)
    D_X, D_H, N_H = 10, 20, 4
    pos = 0
    pos += D_X * D_H
    bias_mask[pos : pos + D_H] = True
    pos += D_H
    for _ in range(N_H - 1):
        pos += D_H * D_H
        bias_mask[pos : pos + D_H] = True
        pos += D_H
    bias_mask[N_HIDDEN + D_H] = True
    bias_mask[N_HIDDEN + N_OUTPUT + D_H] = True
    ale_mask[-1] = True
    return bias_mask, ale_mask


def _bar_colors(bias_mask, ale_mask):
    return [
        "black" if a else ("tab:blue" if b else "tab:red")
        for b, a in zip(bias_mask, ale_mask)
    ]


def _kl_gaussian(mu1, sigma1, mu2, sigma2, eps=1e-8):
    sigma2 = np.maximum(sigma2, eps)
    sigma1 = np.maximum(sigma1, eps)
    return (
        np.log(sigma2 / sigma1)
        + (sigma1**2 + (mu1 - mu2) ** 2) / (2 * sigma2**2)
        - 0.5
    )


# -- diagnostics


def diagnose_std(std_orig, std_nsr, figure_dir):
    corr = np.corrcoef(std_orig, std_nsr)[0, 1]
    collapse_ratio = std_nsr.mean() / (std_orig.mean() + 1e-12)
    print(
        "\n-- std diagnostic --------------------------------------------------"
    )
    print(
        f"  std_orig  mean={std_orig.mean():.4g}  median={np.median(std_orig):.4g}"
    )
    print(
        f"  std_nsr   mean={std_nsr.mean():.4g}  median={np.median(std_nsr):.4g}"
    )
    print(f"  collapse ratio = {collapse_ratio:.4f}   Pearson r = {corr:.4f}")
    print(
        "--------------------------------------------------------------------\n"
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, max(std_orig.max(), std_nsr.max()), 60)
    ax.hist(
        std_orig,
        bins=bins,
        alpha=0.6,
        color="b",
        label="original",
        density=True,
    )
    ax.hist(
        std_nsr, bins=bins, alpha=0.6, color="r", label="NSR", density=True
    )
    ax.set_xlabel(r"$\sigma[\widetilde{\chi}]$")
    ax.set_ylabel("density")
    ax.set_title(
        f"Total std distribution\ncollapse ratio={collapse_ratio:.3f}  r={corr:.3f}"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fname = os.path.join(figure_dir, "std_distribution.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


# -- plotting


def _rel_mse_pct(ref, pred):
    return 100.0 * np.mean((ref - pred) ** 2) / np.mean(ref**2)


def _bar_plot(ax, values, bias_mask, ale_mask, ylabel, title):
    from matplotlib.patches import Patch

    colors = _bar_colors(bias_mask, ale_mask)
    idx = np.arange(len(values))
    non_ale = ~ale_mask
    ax.bar(
        idx[non_ale],
        values[non_ale],
        color=np.array(colors)[non_ale],
        width=1.0,
        linewidth=0,
    )
    ale_idx = np.where(ale_mask)[0]
    if len(ale_idx):
        ax.bar(ale_idx, values[ale_idx], color="black", width=2.0, linewidth=0)
    ax.set_xlabel("Parameter index")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(0, len(values))
    ax.legend(
        handles=[
            Patch(color="tab:red", label="kernel"),
            Patch(color="tab:blue", label="bias"),
            Patch(color="black", label="w_ale"),
        ],
        fontsize=7,
    )


def plot_parity_mean(mean_orig, mean_nsr, figure_dir, mse_lines):
    vmin = min(mean_orig.min(), mean_nsr.min())
    vmax = max(mean_orig.max(), mean_nsr.max())
    rel_mse = _rel_mse_pct(mean_orig, mean_nsr)
    mse_lines.append(f"Mean chi parity  rel-MSE = {rel_mse:.4e} %")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axline((0, 0), slope=1, color="k", lw=1.5, ls="--")
    hb = ax.hexbin(
        mean_orig,
        mean_nsr,
        bins="log",
        cmap="binary",
        mincnt=1,
        extent=[vmin, vmax, vmin, vmax],
    )
    fig.colorbar(hb, ax=ax, label=r"$\log_{10}(N)$")
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_xlabel(r"$\langle\widetilde{\chi}\rangle$ original")
    ax.set_ylabel(r"$\langle\widetilde{\chi}\rangle$ NSR param")
    ax.set_title(f"Mean parity  rel-MSE = {rel_mse:.2e}%")
    ax.set_aspect("equal")
    fig.tight_layout()
    fname = os.path.join(figure_dir, "parity_mean.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_parity_std(std_orig, std_nsr, figure_dir, mse_lines):
    vmin = min(std_orig.min(), std_nsr.min())
    vmax = max(std_orig.max(), std_nsr.max())
    rel_mse = _rel_mse_pct(std_orig, std_nsr)
    mse_lines.append(f"Std  chi parity  rel-MSE = {rel_mse:.4e} %")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axline((0, 0), slope=1, color="k", lw=1.5, ls="--")
    hb = ax.hexbin(
        std_orig,
        std_nsr,
        bins="log",
        cmap="binary",
        mincnt=1,
        extent=[vmin, vmax, vmin, vmax],
    )
    fig.colorbar(hb, ax=ax, label=r"$\log_{10}(N)$")
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_xlabel(r"$\sigma[\widetilde{\chi}]$ original")
    ax.set_ylabel(r"$\sigma[\widetilde{\chi}]$ NSR param")
    ax.set_title(f"Total std parity  rel-MSE = {rel_mse:.2e}%")
    ax.set_aspect("equal")
    fig.tight_layout()
    fname = os.path.join(figure_dir, "parity_std.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_conditional_averages(x_physical, preds_orig, preds_nsr, figure_dir):
    mean_orig = preds_orig.mean(axis=0)
    std_orig = preds_orig.std(axis=0)
    mean_nsr = preds_nsr.mean(axis=0)
    std_nsr = preds_nsr.std(axis=0)
    for feat_name, col in FEATURES:
        cond_var = x_physical[:, col]
        xb, ca_mean_orig = conditional_average(cond_var, mean_orig, NBIN)
        _, ca_std_orig = conditional_average(cond_var, std_orig, NBIN)
        _, ca_mean_nsr = conditional_average(cond_var, mean_nsr, NBIN)
        _, ca_std_nsr = conditional_average(cond_var, std_nsr, NBIN)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xb, ca_mean_orig, "b-", lw=2.0, label="original")
        ax.plot(xb, ca_mean_nsr, "b--", lw=1.5, label="NSR")
        ax.set_xlabel(feat_name)
        ax.set_ylabel(r"$\langle\widetilde{\chi}_{\rm SFS}\rangle$")
        ax.set_title(f"Conditional mean | {feat_name}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fname = os.path.join(
            figure_dir, f"condave_mean_{feat_name.lower()}.pdf"
        )
        fig.savefig(fname)
        plt.close(fig)
        print(f"  Saved {fname}")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xb, ca_std_orig, "r-", lw=2.0, label="original")
        ax.plot(xb, ca_std_nsr, "r--", lw=1.5, label="NSR")
        ax.set_xlabel(feat_name)
        ax.set_ylabel(r"$\sigma[\widetilde{\chi}_{\rm SFS}]$")
        ax.set_title(f"Conditional total std | {feat_name}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fname = os.path.join(
            figure_dir, f"condave_std_{feat_name.lower()}.pdf"
        )
        fig.savefig(fname)
        plt.close(fig)
        print(f"  Saved {fname}")


def plot_weight_bars(
    mu_orig, sigma_orig, mu_nsr, sigma_nsr, bias_mask, ale_mask, figure_dir
):
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax, mu_orig, bias_mask, ale_mask, r"$\mu$", "Original posterior mean"
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_orig_mean.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    nsr_orig = sigma_orig / (np.abs(mu_orig) + 1e-8)
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax,
        nsr_orig,
        bias_mask,
        ale_mask,
        r"$\sigma/|\mu|$",
        "NSR -- original parameters",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_nsr_orig.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    kl = _kl_gaussian(mu_orig, sigma_orig, mu_nsr, sigma_nsr)
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax,
        kl,
        bias_mask,
        ale_mask,
        r"KL$(p_{\rm orig} \| p_{\rm nsr})$",
        "KL divergence per parameter",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_kl.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    nsr_nsr = sigma_nsr / (np.abs(mu_nsr) + 1e-8)
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax,
        nsr_nsr,
        bias_mask,
        ale_mask,
        r"$\sigma/|\mu|$",
        "NSR -- NSR embedding parameters",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_nsr_nsr.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


# -- main


def main():
    parser = argparse.ArgumentParser(
        description="Post-process BNN_CHI_ALE NSR embedding."
    )
    parser.add_argument(
        "--log_folder",
        default="train_log",
        help="Folder containing nsr_embedding.npz (relative to demo/bnn_chi_ale/nsr/). Default: train_log",
    )
    args = parser.parse_args()

    log_folder = os.path.join(_DEMO_DIR, args.log_folder)
    figure_dir = os.path.join(_DEMO_DIR, "Figures")
    mse_log_path = os.path.join(figure_dir, "relative_mse.txt")
    os.makedirs(figure_dir, exist_ok=True)

    print("Loading NSR embedding ...")
    i_max, mu, sigma, nsr = load_nsr_embedding(log_folder)

    print("Loading data ...")
    ds = np.load(DATA_PATH)
    x_scaled = ds["Xtest"][::SUBSAMPLE].astype(np.float32)
    M = x_scaled.shape[0]
    print(f"  {M} test points after subsampling.")
    x_physical = inv_scale_input(x_scaled)

    print("Loading BNN_CHI_ALE ...")
    bnn_ale = BNN_CHI_ALE.from_file(POSTERIOR_PATH)
    joint = bnn_ale.make_joint_posterior()

    print(f"Sampling {N_WEIGHT_SAMPLES} full joint parameter vectors ...")
    with torch.no_grad():
        theta_orig = joint.sample((N_WEIGHT_SAMPLES,)).float()

    print("BNN_CHI_ALE forward -- original parameters ...")
    preds_orig = _preds_physical(bnn_ale, x_scaled, theta_orig)

    print(f"Building NSR parameter samples (only position {i_max} varies) ...")
    w_nsr_np = _make_nsr_samples(mu, sigma, i_max, N_WEIGHT_SAMPLES)
    theta_nsr = torch.from_numpy(w_nsr_np)

    print("BNN_CHI_ALE forward -- NSR parameters ...")
    preds_nsr = _preds_physical(bnn_ale, x_scaled, theta_nsr)

    mean_orig = preds_orig.mean(axis=0)
    std_orig = preds_orig.std(axis=0)
    mean_nsr = preds_nsr.mean(axis=0)
    std_nsr = preds_nsr.std(axis=0)

    diagnose_std(std_orig, std_nsr, figure_dir)

    print("Parity plots ...")
    mse_lines = []
    plot_parity_mean(mean_orig, mean_nsr, figure_dir, mse_lines)
    plot_parity_std(std_orig, std_nsr, figure_dir, mse_lines)
    with open(mse_log_path, "w") as f:
        f.write("\n".join(mse_lines) + "\n")
    print(f"  Saved {mse_log_path}")

    print("Conditional average plots ...")
    plot_conditional_averages(x_physical, preds_orig, preds_nsr, figure_dir)

    print("Weight bar plots ...")
    bias_mask, ale_mask = _make_masks()
    sigma_nsr_params = np.zeros_like(sigma)
    sigma_nsr_params[i_max] = sigma[i_max]
    plot_weight_bars(
        mu, sigma, mu, sigma_nsr_params, bias_mask, ale_mask, figure_dir
    )

    print("Done.")


if __name__ == "__main__":
    main()
