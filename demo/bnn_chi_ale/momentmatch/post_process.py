"""
Post-processing for the BNN_CHI_ALE goal-oriented embedding.
"""

import argparse
import os
import pickle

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
from funnelup.model.functional_encoder import FunctionalParametersEncoder
from funnelup.model.loss import moment_match_loss
from funnelup.utils.conditional_average import conditional_average
from funnelup.utils.torch_utils import load_model

# -- configuration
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


# -- model loading ─────────────────────────────────────────────────────────────


def _read_test_loss(log_folder):
    filename = os.path.join(log_folder, "test_loss.csv")
    vals = np.loadtxt(filename, delimiter=";", skiprows=1)
    if vals.ndim == 1:
        vals = vals[np.newaxis, :]
    best_ind = np.argmin(vals[:, 1])
    if best_ind == vals.shape[0] - 1:
        return "final"
    return vals[best_ind, 0]


def _get_model_it(log_folder):
    iterations = []
    for fn in os.listdir(log_folder):
        if (
            fn.startswith("model_")
            and fn.endswith(".pt")
            and "final" not in fn
        ):
            iterations.append(int(fn[6 : fn.index(".pt")]))
    return np.array(iterations)


def _find_best_model_file(log_folder):
    best_iter = _read_test_loss(log_folder)
    iterations = _get_model_it(log_folder)
    final_path = os.path.join(log_folder, "model_final.pt")
    if best_iter == "final":
        if os.path.exists(final_path):
            return final_path
        return os.path.join(log_folder, f"model_{iterations.max()}.pt")
    ind = np.argmin(abs(iterations - best_iter))
    return os.path.join(log_folder, f"model_{iterations[ind]}.pt")


def make_model(log_folder):
    with open(os.path.join(log_folder, "model_attributes.pkl"), "rb") as f:
        att = pickle.load(f)
    model = FunctionalParametersEncoder(
        data_dim=att["data_dim"],
        latent_dim=att["latent_dim"],
        hidden_units=att["hidden_units"],
        activation_name=att["activation_name"],
        final_activation_name=att.get("final_activation_name", "identity"),
        loss_fn=moment_match_loss,
        min_bounds=att.get("min_bounds"),
        max_bounds=att.get("max_bounds"),
    )
    model_path = _find_best_model_file(log_folder)
    print(f"  Loading model from {model_path}")
    model = load_model(model, model_path)
    model.eval()
    return model


# -- prediction helpers ────────────────────────────────────────────────────────


def _preds_physical(bnn_ale, x_scaled, theta):
    """BNN_CHI_ALE forward: (N,1523) -> (N,M) in physical space."""
    x_t = torch.from_numpy(x_scaled)
    with torch.no_grad():
        return bnn_ale.forward(theta, x_t).numpy()


def _decode_theta(model, theta_t):
    """Encode then decode (N,1523) tensor -> (N,1523) numpy array."""
    with torch.no_grad():
        return model.decoder(model.encoder(theta_t)).numpy()


# -- weight-space helpers ──────────────────────────────────────────────────────


def _make_masks():
    """Return (bias_mask, ale_mask) for the 1523-dim parameter vector.

    Colors: red = kernel weight, blue = bias, green = aleatoric shift.
    Layout:
        [0..1479]   hidden (W+b for 4 layers)
        [1480..1500] mu output layer (Wout_mu + bout_mu)
        [1501..1521] sigma output layer (Wout_sigma + bout_sigma)
        [1522]       w_ale
    """
    bias_mask = np.zeros(N_PARAMS, dtype=bool)
    ale_mask = np.zeros(N_PARAMS, dtype=bool)
    # Hidden biases (same positions as in the 1501-dim BNN_CHI layout)
    pos = 0
    D_X, D_H, N_H = 10, 20, 4
    pos += D_X * D_H
    bias_mask[pos : pos + D_H] = True
    pos += D_H
    for _ in range(N_H - 1):
        pos += D_H * D_H
        bias_mask[pos : pos + D_H] = True
        pos += D_H
    # mu output bias (position N_HIDDEN + 20)
    bias_mask[N_HIDDEN + D_H] = True
    # sigma output bias (position N_HIDDEN + N_OUTPUT + 20)
    bias_mask[N_HIDDEN + N_OUTPUT + D_H] = True
    # aleatoric shift
    ale_mask[-1] = True
    return bias_mask, ale_mask


def _bar_colors(bias_mask, ale_mask):
    colors = []
    for b, a in zip(bias_mask, ale_mask):
        if a:
            colors.append("tab:green")
        elif b:
            colors.append("tab:blue")
        else:
            colors.append("tab:red")
    return colors


def _kl_gaussian(mu1, sigma1, mu2, sigma2, eps=1e-8):
    sigma2 = np.maximum(sigma2, eps)
    sigma1 = np.maximum(sigma1, eps)
    return (
        np.log(sigma2 / sigma1)
        + (sigma1**2 + (mu1 - mu2) ** 2) / (2 * sigma2**2)
        - 0.5
    )


# -- diagnostics ───────────────────────────────────────────────────────────────


def diagnose_std(std_orig, std_dec, figure_dir):
    corr = np.corrcoef(std_orig, std_dec)[0, 1]
    collapse_ratio = std_dec.mean() / (std_orig.mean() + 1e-12)

    print(
        "\n-- std diagnostic --------------------------------------------------"
    )
    print(
        f"  std_orig  mean={std_orig.mean():.4g}  median={np.median(std_orig):.4g}"
        f"  min={std_orig.min():.4g}  max={std_orig.max():.4g}"
    )
    print(
        f"  std_dec   mean={std_dec.mean():.4g}  median={np.median(std_dec):.4g}"
        f"  min={std_dec.min():.4g}  max={std_dec.max():.4g}"
    )
    print(
        f"  collapse ratio  mean(std_dec)/mean(std_orig) = {collapse_ratio:.4f}"
    )
    print(f"  Pearson r(std_orig, std_dec)                 = {corr:.4f}")
    print(
        "--------------------------------------------------------------------\n"
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(0, max(std_orig.max(), std_dec.max()), 60)
    ax.hist(
        std_orig,
        bins=bins,
        alpha=0.6,
        color="b",
        label="original",
        density=True,
    )
    ax.hist(
        std_dec, bins=bins, alpha=0.6, color="r", label="decoded", density=True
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


# -- plotting ──────────────────────────────────────────────────────────────────


def _rel_mse_pct(ref, pred):
    return 100.0 * np.mean((ref - pred) ** 2) / np.mean(ref**2)


def plot_parity_mean(mean_orig, mean_dec, figure_dir, mse_lines):
    vmin = min(mean_orig.min(), mean_dec.min())
    vmax = max(mean_orig.max(), mean_dec.max())
    rel_mse = _rel_mse_pct(mean_orig, mean_dec)
    mse_lines.append(f"Mean chi parity  rel-MSE = {rel_mse:.4e} %")

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axline((0, 0), slope=1, color="k", lw=1.5, ls="--")
    hb = ax.hexbin(
        mean_orig,
        mean_dec,
        bins="log",
        cmap="binary",
        mincnt=1,
        extent=[vmin, vmax, vmin, vmax],
    )
    fig.colorbar(hb, ax=ax, label=r"$\log_{10}(N)$")
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_xlabel(r"$\langle\widetilde{\chi}\rangle$ original")
    ax.set_ylabel(r"$\langle\widetilde{\chi}\rangle$ decoded")
    ax.set_title(f"Mean parity  rel-MSE = {rel_mse:.2e}%")
    ax.set_aspect("equal")
    fig.tight_layout()
    fname = os.path.join(figure_dir, "parity_mean.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_parity_std(std_orig, std_dec, figure_dir, mse_lines):
    vmin = min(std_orig.min(), std_dec.min())
    vmax = max(std_orig.max(), std_dec.max())
    rel_mse = _rel_mse_pct(std_orig, std_dec)
    mse_lines.append(f"Std  chi parity  rel-MSE = {rel_mse:.4e} %")

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axline((0, 0), slope=1, color="k", lw=1.5, ls="--")
    hb = ax.hexbin(
        std_orig,
        std_dec,
        bins="log",
        cmap="binary",
        mincnt=1,
        extent=[vmin, vmax, vmin, vmax],
    )
    fig.colorbar(hb, ax=ax, label=r"$\log_{10}(N)$")
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_xlabel(r"$\sigma[\widetilde{\chi}]$ original")
    ax.set_ylabel(r"$\sigma[\widetilde{\chi}]$ decoded")
    ax.set_title(f"Total std parity  rel-MSE = {rel_mse:.2e}%")
    ax.set_aspect("equal")
    fig.tight_layout()
    fname = os.path.join(figure_dir, "parity_std.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_conditional_averages(x_physical, preds_orig, preds_dec, figure_dir):
    mean_orig = preds_orig.mean(axis=0)
    std_orig = preds_orig.std(axis=0)
    mean_dec = preds_dec.mean(axis=0)
    std_dec = preds_dec.std(axis=0)

    for feat_name, col in FEATURES:
        cond_var = x_physical[:, col]
        xb, ca_mean_orig = conditional_average(cond_var, mean_orig, NBIN)
        _, ca_std_orig = conditional_average(cond_var, std_orig, NBIN)
        _, ca_mean_dec = conditional_average(cond_var, mean_dec, NBIN)
        _, ca_std_dec = conditional_average(cond_var, std_dec, NBIN)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xb, ca_mean_orig, "b-", lw=2.0, label="original")
        ax.plot(xb, ca_mean_dec, "b--", lw=1.5, label="decoded")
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
        ax.plot(xb, ca_std_dec, "r--", lw=1.5, label="decoded")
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


def plot_weight_bars(
    mu_orig, sigma_orig, mu_dec, sigma_dec, bias_mask, ale_mask, figure_dir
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
        ax, mu_dec, bias_mask, ale_mask, r"$\mu$", "Decoded parameter mean"
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_dec_mean.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    kl = _kl_gaussian(mu_orig, sigma_orig, mu_dec, sigma_dec)
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax,
        kl,
        bias_mask,
        ale_mask,
        r"KL$(p_{\rm orig} \| p_{\rm dec})$",
        "KL divergence per parameter",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_kl.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    nsr_dec = sigma_dec / (np.abs(mu_dec) + 1e-8)
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax,
        nsr_dec,
        bias_mask,
        ale_mask,
        r"$\sigma / |\mu|$",
        "Noise-to-signal ratio -- decoded parameters",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_nsr_dec.pdf")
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
        r"$\sigma / |\mu|$",
        "Noise-to-signal ratio -- original parameters",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_nsr_orig.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


# -- main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Post-process a BNN_CHI_ALE embedding run."
    )
    parser.add_argument(
        "--log_folder",
        default="train_log",
        help="Training log folder (relative to demo/bnn_chi_ale/). Default: train_log",
    )
    args = parser.parse_args()

    log_folder = os.path.join(_DEMO_DIR, args.log_folder)

    with open(os.path.join(log_folder, "model_attributes.pkl"), "rb") as f:
        att = pickle.load(f)
    latent_dim = att["latent_dim"]

    figure_dir = os.path.join(_DEMO_DIR, "Figures", f"{latent_dim}dim")
    mse_log_path = os.path.join(figure_dir, "relative_mse.txt")
    os.makedirs(figure_dir, exist_ok=True)

    # -- load data
    print("Loading data ...")
    ds = np.load(DATA_PATH)
    x_scaled = ds["Xtest"][::SUBSAMPLE].astype(np.float32)
    M = x_scaled.shape[0]
    print(f"  {M} test points after subsampling.")
    x_physical = inv_scale_input(x_scaled)

    # -- load BNN_CHI_ALE and encoder
    print("Loading BNN_CHI_ALE ...")
    bnn_ale = BNN_CHI_ALE.from_file(POSTERIOR_PATH)
    joint = bnn_ale.make_joint_posterior()

    print("Loading embedding model ...")
    enc_model = make_model(log_folder)

    # -- sample joint parameters
    print(f"Sampling {N_WEIGHT_SAMPLES} joint parameter vectors ...")
    with torch.no_grad():
        theta = joint.sample((N_WEIGHT_SAMPLES,)).float()  # (N, 1523)

    # -- original predictions
    print("BNN_CHI_ALE forward -- original parameters ...")
    preds_orig = _preds_physical(bnn_ale, x_scaled, theta)  # (N, M)

    # -- independent draw for the embedded ensemble, so parity measures the
    # distribution match, not a paired reconstruction
    print(f"Sampling {N_WEIGHT_SAMPLES} embedded samples ...")
    with torch.no_grad():
        theta_indep = joint.sample((N_WEIGHT_SAMPLES,)).float()  # (N, 1523)

    # -- encode -> decode -> forward
    print("Encoding + decoding parameters ...")
    theta_dec_np = _decode_theta(enc_model, theta_indep)  # (N, 1523)
    theta_dec_t = torch.from_numpy(theta_dec_np.astype(np.float32))

    print("BNN_CHI_ALE forward -- decoded parameters ...")
    preds_dec = _preds_physical(bnn_ale, x_scaled, theta_dec_t)  # (N, M)

    mean_orig = preds_orig.mean(axis=0)
    std_orig = preds_orig.std(axis=0)
    mean_dec = preds_dec.mean(axis=0)
    std_dec = preds_dec.std(axis=0)

    diagnose_std(std_orig, std_dec, figure_dir)

    print("Parity plots ...")
    mse_lines = []
    plot_parity_mean(mean_orig, mean_dec, figure_dir, mse_lines)
    plot_parity_std(std_orig, std_dec, figure_dir, mse_lines)
    with open(mse_log_path, "w") as f:
        f.write("\n".join(mse_lines) + "\n")
    print(f"  Saved {mse_log_path}")

    print("Conditional average plots ...")
    plot_conditional_averages(x_physical, preds_orig, preds_dec, figure_dir)

    print("Weight/parameter bar plots ...")
    bias_mask, ale_mask = _make_masks()

    # Original distribution from the joint prior
    joint_mu = joint.base_dist.loc.numpy()  # (1523,)
    joint_sigma = joint.base_dist.scale.numpy()  # (1523,)

    # Decoded distribution: empirical mean/std over N decoded samples
    mu_dec_bar = theta_dec_np.mean(axis=0)
    sigma_dec_bar = theta_dec_np.std(axis=0)

    plot_weight_bars(
        joint_mu,
        joint_sigma,
        mu_dec_bar,
        sigma_dec_bar,
        bias_mask,
        ale_mask,
        figure_dir,
    )

    print("Done.")


if __name__ == "__main__":
    main()
