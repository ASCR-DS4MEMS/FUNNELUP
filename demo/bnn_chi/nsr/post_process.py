"""
Post-processing for the NSR BNN embedding.

Compares chi_SFS predictions from the full posterior against predictions
where only the max-NSR weight is sampled and all others are fixed at their
posterior mean.

Run from demo/bnn_chi_nsr/:
    python post_process.py [--log_folder train_log]

Requires:
    train_log/nsr_embedding.npz   -- output of embedding.py
    ../../bnn_utils/bestLRM10D_posterior.npz
    ../../bnn_utils/Scaled_March16_KmeansOutput_AllCase_lrmScale_10D.npz
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from funnelup.functions.bnn_chi import (
    BNN_CHI,
    _n_weights,
    inv_scale_input,
    inv_scale_output_lrm,
)
from funnelup.utils.conditional_average import conditional_average

# ── configuration ─────────────────────────────────────────────────────────────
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

FEATURES = [
    ("FC", 0),
    ("FCvar", 1),
    ("ChicF", 2),
    ("FD", 9),
]

D_X, D_H, N_H, D_Y = 10, 20, 4, 1


# ── NSR embedding loading ──────────────────────────────────────────────────────


def load_nsr_embedding(log_folder):
    path = os.path.join(log_folder, "nsr_embedding.npz")
    data = np.load(path)
    i_max = int(data["i_max"])
    mu = data["mu"].astype(np.float32)
    sigma = data["sigma"].astype(np.float32)
    nsr = data["nsr"].astype(np.float32)
    print(f"  Max-NSR index: {i_max}  (NSR={nsr[i_max]:.4f})")
    return i_max, mu, sigma, nsr


# ── weight sampling ────────────────────────────────────────────────────────────


def _make_nsr_weight_samples(mu, sigma, i_max, n_samples):
    """N weight vectors where only weight[i_max] is sampled; all others = mu."""
    w = np.tile(mu, (n_samples, 1))  # (N, 1501)
    w[:, i_max] = mu[i_max] + np.random.randn(n_samples) * sigma[i_max]
    return w.astype(np.float32)


# ── prediction helpers ─────────────────────────────────────────────────────────


def _preds_physical(bnn, x_scaled, w_samples):
    """BNN forward pass: (N,1501) weight samples -> (N,M) in physical space."""
    x_t = torch.from_numpy(x_scaled)
    with torch.no_grad():
        preds_sc = bnn.forward(w_samples, x_t).numpy()  # (N, M)
    return np.stack(
        [
            inv_scale_output_lrm(preds_sc[i], x_scaled)
            for i in range(preds_sc.shape[0])
        ]
    )  # (N, M)


# ── weight-space helpers ───────────────────────────────────────────────────────


def _make_bias_mask():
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


def _bar_colors(bias_mask):
    return ["tab:blue" if b else "tab:red" for b in bias_mask]


def _kl_gaussian(mu1, sigma1, mu2, sigma2, eps=1e-8):
    sigma2 = np.maximum(sigma2, eps)
    sigma1 = np.maximum(sigma1, eps)
    return (
        np.log(sigma2 / sigma1)
        + (sigma1**2 + (mu1 - mu2) ** 2) / (2 * sigma2**2)
        - 0.5
    )


# ── diagnostics ───────────────────────────────────────────────────────────────


def diagnose_std(std_orig, std_nsr, figure_dir):
    corr = np.corrcoef(std_orig, std_nsr)[0, 1]
    collapse_ratio = std_nsr.mean() / (std_orig.mean() + 1e-12)

    print(
        "\n-- std diagnostic --------------------------------------------------"
    )
    print(
        f"  std_orig  mean={std_orig.mean():.4g}  median={np.median(std_orig):.4g}"
        f"  min={std_orig.min():.4g}  max={std_orig.max():.4g}"
    )
    print(
        f"  std_nsr   mean={std_nsr.mean():.4g}  median={np.median(std_nsr):.4g}"
        f"  min={std_nsr.min():.4g}  max={std_nsr.max():.4g}"
    )
    print(
        f"  collapse ratio  mean(std_nsr)/mean(std_orig) = {collapse_ratio:.4f}"
    )
    print(f"  Pearson r(std_orig, std_nsr)                 = {corr:.4f}")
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
    ax.set_xlabel(r"$\sigma_{\rm epi}[\widetilde{\chi}]$")
    ax.set_ylabel("density")
    ax.set_title(
        f"Epistemic std distribution\n"
        f"collapse ratio={collapse_ratio:.3f}  r={corr:.3f}"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fname = os.path.join(figure_dir, "std_distribution.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


# ── plotting ───────────────────────────────────────────────────────────────────


def _rel_mse_pct(ref, pred):
    return 100.0 * np.mean((ref - pred) ** 2) / np.mean(ref**2)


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
    ax.set_xlabel(r"$\langle\widetilde{\chi}\rangle$ original weights")
    ax.set_ylabel(r"$\langle\widetilde{\chi}\rangle$ NSR weight")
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
    ax.set_xlabel(r"$\sigma_{\rm epi}[\widetilde{\chi}]$ original weights")
    ax.set_ylabel(r"$\sigma_{\rm epi}[\widetilde{\chi}]$ NSR weight")
    ax.set_title(f"Epistemic std parity  rel-MSE = {rel_mse:.2e}%")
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
        ax.set_ylabel(r"$\sigma_{\rm epi}[\widetilde{\chi}_{\rm SFS}]$")
        ax.set_title(f"Conditional epistemic std | {feat_name}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fname = os.path.join(
            figure_dir, f"condave_std_{feat_name.lower()}.pdf"
        )
        fig.savefig(fname)
        plt.close(fig)
        print(f"  Saved {fname}")


def _bar_plot(ax, values, bias_mask, ylabel, title):
    from matplotlib.patches import Patch

    colors = _bar_colors(bias_mask)
    ax.bar(
        np.arange(len(values)), values, color=colors, width=1.0, linewidth=0
    )
    ax.set_xlabel("Weight index")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(0, len(values))
    ax.legend(
        handles=[
            Patch(color="tab:red", label="kernel"),
            Patch(color="tab:blue", label="bias"),
        ],
        fontsize=7,
    )


def plot_weight_bars(
    mu_orig, sigma_orig, mu_nsr, sigma_nsr, bias_mask, figure_dir
):
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(ax, mu_orig, bias_mask, r"$\mu$", "Original posterior mean")
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_orig_mean.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(ax, mu_nsr, bias_mask, r"$\mu$", "NSR weight mean")
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_nsr_mean.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    kl = _kl_gaussian(mu_orig, sigma_orig, mu_nsr, sigma_nsr)
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax,
        kl,
        bias_mask,
        r"KL$(p_{\rm orig} \| p_{\rm nsr})$",
        "KL divergence per weight",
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
        r"$\sigma / |\mu|$",
        "Noise-to-signal ratio -- NSR weights",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_nsr_nsr.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    nsr_orig = sigma_orig / (np.abs(mu_orig) + 1e-8)
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax,
        nsr_orig,
        bias_mask,
        r"$\sigma / |\mu|$",
        "Noise-to-signal ratio -- original weights",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_nsr_orig.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


# ── main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Post-process the NSR BNN embedding."
    )
    parser.add_argument(
        "--log_folder",
        default="train_log",
        help="Folder containing nsr_embedding.npz (relative to demo/bnn_chi_nsr/). Default: train_log",
    )
    args = parser.parse_args()

    log_folder = os.path.join(_DEMO_DIR, args.log_folder)
    figure_dir = os.path.join(_DEMO_DIR, "Figures")
    mse_log_path = os.path.join(figure_dir, "relative_mse.txt")
    os.makedirs(figure_dir, exist_ok=True)

    # ── load NSR embedding ────────────────────────────────────────────────────
    print("Loading NSR embedding ...")
    i_max, mu, sigma, nsr = load_nsr_embedding(log_folder)

    # ── load data ─────────────────────────────────────────────────────────────
    print("Loading data ...")
    ds = np.load(DATA_PATH)
    x_scaled = ds["Xtest"][::SUBSAMPLE].astype(np.float32)
    M = x_scaled.shape[0]
    print(f"  {M} test points after subsampling.")
    x_physical = inv_scale_input(x_scaled)

    # ── load BNN ──────────────────────────────────────────────────────────────
    print("Loading BNN posterior ...")
    bnn = BNN_CHI.from_file(POSTERIOR_PATH)

    # ── original predictions (all weights sampled) ────────────────────────────
    print(f"Sampling {N_WEIGHT_SAMPLES} full weight vectors ...")
    w_orig = bnn.sample_weights(N_WEIGHT_SAMPLES)  # (N, 1501)

    print("BNN forward -- original weights ...")
    preds_orig = _preds_physical(bnn, x_scaled, w_orig)  # (N, M)

    # ── NSR predictions (only max-NSR weight sampled) ─────────────────────────
    print(f"Building NSR weight samples (only weight {i_max} varies) ...")
    w_nsr_np = _make_nsr_weight_samples(mu, sigma, i_max, N_WEIGHT_SAMPLES)
    w_nsr_t = torch.from_numpy(w_nsr_np)

    print("BNN forward -- NSR weights ...")
    preds_nsr = _preds_physical(bnn, x_scaled, w_nsr_t)  # (N, M)

    mean_orig = preds_orig.mean(axis=0)
    std_orig = preds_orig.std(axis=0)
    mean_nsr = preds_nsr.mean(axis=0)
    std_nsr = preds_nsr.std(axis=0)

    # ── diagnostics ───────────────────────────────────────────────────────────
    diagnose_std(std_orig, std_nsr, figure_dir)

    # ── parity plots ──────────────────────────────────────────────────────────
    print("Parity plots ...")
    mse_lines = []
    plot_parity_mean(mean_orig, mean_nsr, figure_dir, mse_lines)
    plot_parity_std(std_orig, std_nsr, figure_dir, mse_lines)
    with open(mse_log_path, "w") as f:
        f.write("\n".join(mse_lines) + "\n")
    print(f"  Saved {mse_log_path}")

    # ── conditional average plots ─────────────────────────────────────────────
    print("Conditional average plots ...")
    plot_conditional_averages(x_physical, preds_orig, preds_nsr, figure_dir)

    # ── weight bar plots ──────────────────────────────────────────────────────
    # NSR weight distribution: only i_max has non-zero std; all others = mu
    print("Weight bar plots ...")
    bias_mask = _make_bias_mask()

    sigma_nsr_weights = np.zeros_like(sigma)
    sigma_nsr_weights[i_max] = sigma[i_max]  # only the sampled weight varies

    plot_weight_bars(mu, sigma, mu, sigma_nsr_weights, bias_mask, figure_dir)

    print("Done.")


if __name__ == "__main__":
    main()
