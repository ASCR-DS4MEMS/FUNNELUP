"""
Post-processing for the BNN_CHI_ALE active subspace embedding.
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
from funnelup.utils.active_subspace import Scalarization
from funnelup.utils.conditional_average import conditional_average

SCALARIZATIONS = [
    Scalarization.MEAN,
    Scalarization.RMS,
    Scalarization.MSE,
    Scalarization.MSE_INV,
    Scalarization.KL,
]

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


# -- active subspace loading


def load_active_subspace(log_folder, scal_name):
    path = os.path.join(log_folder, f"active_subspace_{scal_name}.npz")
    data = np.load(path)
    W = data["W"].astype(np.float32)  # (1523, N_AS)
    mu = data["mu"].astype(np.float32)  # (1523,)
    print(f"  Loaded {scal_name} active subspace  W shape={W.shape}")
    return W, mu


# -- prediction / reconstruction helpers


def _preds_physical(bnn_ale, x_scaled, theta):
    x_t = torch.from_numpy(x_scaled)
    with torch.no_grad():
        return bnn_ale.forward(theta, x_t).numpy()


def _reconstruct_params(theta_np, W, mu):
    """Project (N, 1523) parameter samples onto active subspace and reconstruct.

    theta_rec = mu + W W^T (theta - mu)
    """
    diff = theta_np - mu  # (N, 1523)
    z = diff @ W  # (N, N_AS)
    return (mu + z @ W.T).astype(np.float32)  # (N, 1523)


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


def diagnose_std(std_orig, std_rec, figure_dir):
    corr = np.corrcoef(std_orig, std_rec)[0, 1]
    collapse_ratio = std_rec.mean() / (std_orig.mean() + 1e-12)
    print(
        "\n-- std diagnostic --------------------------------------------------"
    )
    print(
        f"  std_orig  mean={std_orig.mean():.4g}  median={np.median(std_orig):.4g}"
    )
    print(
        f"  std_rec   mean={std_rec.mean():.4g}  median={np.median(std_rec):.4g}"
    )
    print(f"  collapse ratio = {collapse_ratio:.4f}   Pearson r = {corr:.4f}")
    print(
        "--------------------------------------------------------------------\n"
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, max(std_orig.max(), std_rec.max()), 60)
    ax.hist(
        std_orig,
        bins=bins,
        alpha=0.6,
        color="b",
        label="original",
        density=True,
    )
    ax.hist(
        std_rec,
        bins=bins,
        alpha=0.6,
        color="r",
        label="reconstructed",
        density=True,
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


def plot_parity_mean(mean_orig, mean_rec, figure_dir, mse_lines):
    vmin = min(mean_orig.min(), mean_rec.min())
    vmax = max(mean_orig.max(), mean_rec.max())
    rel_mse = _rel_mse_pct(mean_orig, mean_rec)
    mse_lines.append(f"Mean chi parity  rel-MSE = {rel_mse:.4e} %")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axline((0, 0), slope=1, color="k", lw=1.5, ls="--")
    hb = ax.hexbin(
        mean_orig,
        mean_rec,
        bins="log",
        cmap="binary",
        mincnt=1,
        extent=[vmin, vmax, vmin, vmax],
    )
    fig.colorbar(hb, ax=ax, label=r"$\log_{10}(N)$")
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_xlabel(r"$\langle\widetilde{\chi}\rangle$ original")
    ax.set_ylabel(r"$\langle\widetilde{\chi}\rangle$ reconstructed")
    ax.set_title(f"Mean parity  rel-MSE = {rel_mse:.2e}%")
    ax.set_aspect("equal")
    fig.tight_layout()
    fname = os.path.join(figure_dir, "parity_mean.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_parity_std(std_orig, std_rec, figure_dir, mse_lines):
    vmin = min(std_orig.min(), std_rec.min())
    vmax = max(std_orig.max(), std_rec.max())
    rel_mse = _rel_mse_pct(std_orig, std_rec)
    mse_lines.append(f"Std  chi parity  rel-MSE = {rel_mse:.4e} %")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axline((0, 0), slope=1, color="k", lw=1.5, ls="--")
    hb = ax.hexbin(
        std_orig,
        std_rec,
        bins="log",
        cmap="binary",
        mincnt=1,
        extent=[vmin, vmax, vmin, vmax],
    )
    fig.colorbar(hb, ax=ax, label=r"$\log_{10}(N)$")
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_xlabel(r"$\sigma[\widetilde{\chi}]$ original")
    ax.set_ylabel(r"$\sigma[\widetilde{\chi}]$ reconstructed")
    ax.set_title(f"Total std parity  rel-MSE = {rel_mse:.2e}%")
    ax.set_aspect("equal")
    fig.tight_layout()
    fname = os.path.join(figure_dir, "parity_std.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_conditional_averages(x_physical, preds_orig, preds_rec, figure_dir):
    mean_orig = preds_orig.mean(axis=0)
    std_orig = preds_orig.std(axis=0)
    mean_rec = preds_rec.mean(axis=0)
    std_rec = preds_rec.std(axis=0)
    for feat_name, col in FEATURES:
        cond_var = x_physical[:, col]
        xb, ca_mean_orig = conditional_average(cond_var, mean_orig, NBIN)
        _, ca_std_orig = conditional_average(cond_var, std_orig, NBIN)
        _, ca_mean_rec = conditional_average(cond_var, mean_rec, NBIN)
        _, ca_std_rec = conditional_average(cond_var, std_rec, NBIN)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xb, ca_mean_orig, "b-", lw=2.0, label="original")
        ax.plot(xb, ca_mean_rec, "b--", lw=1.5, label="reconstructed")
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
        ax.plot(xb, ca_std_rec, "r--", lw=1.5, label="reconstructed")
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
    mu_orig, sigma_orig, mu_rec, sigma_rec, bias_mask, ale_mask, figure_dir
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

    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax,
        mu_rec,
        bias_mask,
        ale_mask,
        r"$\mu$",
        "Reconstructed parameter mean",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_rec_mean.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    kl = _kl_gaussian(mu_orig, sigma_orig, mu_rec, sigma_rec)
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax,
        kl,
        bias_mask,
        ale_mask,
        r"KL$(p_{\rm orig} \| p_{\rm rec})$",
        "KL divergence per parameter",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_kl.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    nsr_rec = sigma_rec / (np.abs(mu_rec) + 1e-8)
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax,
        nsr_rec,
        bias_mask,
        ale_mask,
        r"$\sigma/|\mu|$",
        "NSR -- reconstructed parameters",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_nsr_rec.pdf")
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


# -- main


def main():
    parser = argparse.ArgumentParser(
        description="Post-process BNN_CHI_ALE active subspace embeddings."
    )
    parser.add_argument(
        "--log_folder",
        default="train_log",
        help="Folder containing active_subspace_*.npz files (relative to demo/bnn_chi_ale/as/). Default: train_log",
    )
    args = parser.parse_args()

    log_folder = os.path.join(_DEMO_DIR, args.log_folder)

    print("Loading data ...")
    ds = np.load(DATA_PATH)
    x_scaled = ds["Xtest"][::SUBSAMPLE].astype(np.float32)
    M = x_scaled.shape[0]
    print(f"  {M} test points after subsampling.")
    x_physical = inv_scale_input(x_scaled)

    print("Loading BNN_CHI_ALE ...")
    bnn_ale = BNN_CHI_ALE.from_file(POSTERIOR_PATH)
    joint = bnn_ale.make_joint_posterior()
    mu_joint = joint.base_dist.loc.numpy()
    sigma_joint = joint.base_dist.scale.numpy()
    bias_mask, ale_mask = _make_masks()

    print(f"Sampling {N_WEIGHT_SAMPLES} joint parameter vectors ...")
    with torch.no_grad():
        theta = joint.sample((N_WEIGHT_SAMPLES,)).float()

    # Independent draw for the reconstructed (embedded) ensemble, so parity
    # measures the distribution match, not a paired reconstruction.
    print(f"Sampling {N_WEIGHT_SAMPLES} embedded samples ...")
    with torch.no_grad():
        theta_indep_np = joint.sample((N_WEIGHT_SAMPLES,)).float().numpy()

    print("BNN_CHI_ALE forward -- original parameters ...")
    preds_orig = _preds_physical(bnn_ale, x_scaled, theta)
    mean_orig = preds_orig.mean(axis=0)
    std_orig = preds_orig.std(axis=0)

    # -- eigenvalue spectrum (all scalarizations superimposed)
    top_figures_dir = os.path.join(_DEMO_DIR, "Figures")
    os.makedirs(top_figures_dir, exist_ok=True)
    fig_ev, ax_ev = plt.subplots(figsize=(7, 4))
    n_show = 20
    for scal in SCALARIZATIONS:
        npz_path = os.path.join(log_folder, f"active_subspace_{scal.name}.npz")
        if not os.path.exists(npz_path):
            continue
        evals = np.load(npz_path)["eigenvalues"]
        ax_ev.semilogy(
            np.arange(1, n_show + 1),
            evals[:n_show],
            "o-",
            ms=4,
            label=scal.name,
        )
    ax_ev.set_xlabel("Index")
    ax_ev.set_ylabel("Eigenvalue")
    ax_ev.set_title("Active subspace eigenvalue spectrum (BNN_CHI_ALE)")
    ax_ev.legend(fontsize=8)
    ax_ev.grid(True, which="both", alpha=0.3)
    fig_ev.tight_layout()
    fname_ev = os.path.join(top_figures_dir, "eigenvalue_spectrum.pdf")
    fig_ev.savefig(fname_ev)
    plt.close(fig_ev)
    print(f"  Saved {fname_ev}")

    # -- loop over scalarizations
    for scal in SCALARIZATIONS:
        npz_path = os.path.join(log_folder, f"active_subspace_{scal.name}.npz")
        if not os.path.exists(npz_path):
            print(f"\nSkipping {scal.name} -- {npz_path} not found.")
            continue

        print(f"\n== {scal.name} " + "=" * 55)
        W, mu_as = load_active_subspace(log_folder, scal.name)

        figure_dir = os.path.join(_DEMO_DIR, "Figures", scal.name)
        mse_log_path = os.path.join(figure_dir, "relative_mse.txt")
        os.makedirs(figure_dir, exist_ok=True)

        theta_rec_np = _reconstruct_params(
            theta_indep_np, W, mu_as
        )  # (N, 1523)
        theta_rec_t = torch.from_numpy(theta_rec_np)
        preds_rec = _preds_physical(bnn_ale, x_scaled, theta_rec_t)

        mean_rec = preds_rec.mean(axis=0)
        std_rec = preds_rec.std(axis=0)

        diagnose_std(std_orig, std_rec, figure_dir)

        mse_lines = []
        plot_parity_mean(mean_orig, mean_rec, figure_dir, mse_lines)
        plot_parity_std(std_orig, std_rec, figure_dir, mse_lines)
        with open(mse_log_path, "w") as f:
            f.write("\n".join(mse_lines) + "\n")
        print(f"  Saved {mse_log_path}")

        plot_conditional_averages(
            x_physical, preds_orig, preds_rec, figure_dir
        )

        mu_rec_bar = theta_rec_np.mean(axis=0)
        sigma_rec_bar = theta_rec_np.std(axis=0)
        plot_weight_bars(
            mu_joint,
            sigma_joint,
            mu_rec_bar,
            sigma_rec_bar,
            bias_mask,
            ale_mask,
            figure_dir,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
