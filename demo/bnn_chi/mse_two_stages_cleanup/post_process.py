"""
Post-processing for the anchored two-stage BNN-chi fluctuation embedding.

Compares chi_SFS predictions made with the original weight posterior against
predictions made with weights reconstructed through the encoder-decoder.
The encoder-decoder operates on standardized fluctuations (see embedding.py)
so the round trip is

    w -> (w - w_mean) / sigma -> decoder(encoder(.)) -> w_mean + sigma * w_dec

All figures and metrics are identical to the mse demo so runs can be
compared side by side.

Run from demo/bnn_chi/mse_two_stages3/:
    python post_process.py

Requires (relative to demo/bnn_chi/mse_two_stages3/):
    train_log/
    ../../../bnn_utils/bestLRM10D_posterior.npz
    ../../../bnn_utils/Scaled_March16_KmeansOutput_AllCase_lrmScale_10D.npz
"""

import argparse
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import torch

from gonue.functions.bnn_chi import (
    BNN_CHI,
    _n_weights,
    inv_scale_input,
    inv_scale_output_lrm,
)
from gonue.model.functional_encoder import FunctionalParametersEncoder
from gonue.model.loss import mse_loss
from gonue.utils.conditional_average import conditional_average
from gonue.utils.torch_utils import load_model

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


# ── model loading ──────────────────────────────────────────────────────────────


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
        # Training interrupted before final save — use latest checkpoint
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
        loss_fn=mse_loss,
        min_bounds=att.get("min_bounds"),
        max_bounds=att.get("max_bounds"),
    )
    model_path = _find_best_model_file(log_folder)
    print(f"  Loading model from {model_path}")
    model = load_model(model, model_path)
    model.eval()
    return model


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


def _decode_weights(model, w_samples_t, mu_t, sigma_t):
    """Encode then decode in standardized fluctuation space:
    (N,1501) -> (N,1501) numpy.

    The autoencoder was trained on (w - w_mean) / sigma, so the decoded
    standardized perturbation is mapped back to full weights as
    w_mean + sigma * w_dec.
    """
    with torch.no_grad():
        delta_std = (w_samples_t - mu_t) / sigma_t
        w_dec = model.decoder(model.encoder(delta_std))
        return (mu_t + sigma_t * w_dec).numpy()


# ── weight-space helpers ───────────────────────────────────────────────────────


def _make_bias_mask():
    """Boolean mask: True at bias positions in the 1501-weight vector."""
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
    """KL(N(mu1,sigma1) || N(mu2,sigma2)), per element."""
    sigma2 = np.maximum(sigma2, eps)
    sigma1 = np.maximum(sigma1, eps)
    return (
        np.log(sigma2 / sigma1)
        + (sigma1**2 + (mu1 - mu2) ** 2) / (2 * sigma2**2)
        - 0.5
    )


# ── diagnostics ───────────────────────────────────────────────────────────────


def diagnose_std(std_orig, std_dec, figure_dir):
    """Print and plot statistics that explain a high std relative MSE.

    The most common cause with a low-dimensional embedding is posterior
    collapse: the decoder maps all latent codes to nearly identical weight
    vectors, so the decoded ensemble has std_dec ≈ 0 everywhere while
    std_orig is finite.  The relative MSE then approaches 100%.
    """
    corr = np.corrcoef(std_orig, std_dec)[0, 1]
    collapse_ratio = std_dec.mean() / (std_orig.mean() + 1e-12)

    print("\n── std diagnostic ──────────────────────────────────────────")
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
    if collapse_ratio < 0.1:
        print(
            "  -> POSTERIOR COLLAPSE: decoded weights nearly identical across"
            " samples — the embedding discards epistemic variance."
        )
    elif corr < 0.5:
        print(
            "  -> LOW CORRELATION: decoded std is present but uncorrelated"
            " with original std."
        )
    print("────────────────────────────────────────────────────────────\n")

    # Distribution comparison histogram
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
    """100 * MSE(ref, pred) / mean(ref²)."""
    return 100.0 * np.mean((ref - pred) ** 2) / np.mean(ref**2)


def plot_parity_mean(mean_orig, mean_dec, figure_dir, mse_lines):
    vmin = min(mean_orig.min(), mean_dec.min())
    vmax = max(mean_orig.max(), mean_dec.max())
    rel_mse = _rel_mse_pct(mean_orig, mean_dec)
    mse_lines.append(f"Mean chi parity  rel-MSE = {rel_mse:.4f} %")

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
    ax.set_xlabel(r"$\langle\widetilde{\chi}\rangle$ original weights")
    ax.set_ylabel(r"$\langle\widetilde{\chi}\rangle$ decoded weights")
    ax.set_title(f"Mean parity  rel-MSE = {rel_mse:.2f}%")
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
    mse_lines.append(f"Std  chi parity  rel-MSE = {rel_mse:.4f} %")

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
    ax.set_xlabel(r"$\sigma_{\rm epi}[\widetilde{\chi}]$ original weights")
    ax.set_ylabel(r"$\sigma_{\rm epi}[\widetilde{\chi}]$ decoded weights")
    ax.set_title(f"Epistemic std parity  rel-MSE = {rel_mse:.2f}%")
    ax.set_aspect("equal")
    fig.tight_layout()
    fname = os.path.join(figure_dir, "parity_std.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


def plot_conditional_averages(x_physical, preds_orig, preds_dec, figure_dir):
    mean_orig = preds_orig.mean(axis=0)  # (M,)
    std_orig = preds_orig.std(axis=0)
    mean_dec = preds_dec.mean(axis=0)
    std_dec = preds_dec.std(axis=0)

    for feat_name, col in FEATURES:
        cond_var = x_physical[:, col]
        xb, ca_mean_orig = conditional_average(cond_var, mean_orig, NBIN)
        _, ca_std_orig = conditional_average(cond_var, std_orig, NBIN)
        _, ca_mean_dec = conditional_average(cond_var, mean_dec, NBIN)
        _, ca_std_dec = conditional_average(cond_var, std_dec, NBIN)

        # conditional mean — original vs decoded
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

        # conditional epistemic std — original vs decoded
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xb, ca_std_orig, "r-", lw=2.0, label="original")
        ax.plot(xb, ca_std_dec, "r--", lw=1.5, label="decoded")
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
    colors = _bar_colors(bias_mask)
    idx = np.arange(len(values))
    ax.bar(idx, values, color=colors, width=1.0, linewidth=0)
    ax.set_xlabel("Weight index")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(0, len(values))
    # legend proxy
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(color="tab:red", label="kernel"),
            Patch(color="tab:blue", label="bias"),
        ],
        fontsize=7,
    )


def plot_weight_bars(
    mu_orig, sigma_orig, mu_dec, sigma_dec, bias_mask, figure_dir
):
    # 1. Original weight means
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(ax, mu_orig, bias_mask, r"$\mu$", "Original posterior mean")
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_orig_mean.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    # 2. Decoded weight means
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(ax, mu_dec, bias_mask, r"$\mu$", "Decoded weight mean")
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_dec_mean.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    # 3. KL divergence per weight: KL(original || decoded)
    kl = _kl_gaussian(mu_orig, sigma_orig, mu_dec, sigma_dec)
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax,
        kl,
        bias_mask,
        r"KL$(p_{\rm orig} \| p_{\rm dec})$",
        "KL divergence per weight",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_kl.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    # 4. NSR (std/|mean|) for decoded weights
    nsr_dec = sigma_dec / (np.abs(mu_dec) + 1e-8)
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax,
        nsr_dec,
        bias_mask,
        r"$\sigma / |\mu|$",
        "Noise-to-signal ratio — decoded weights",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_nsr_dec.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")

    # 5. NSR (std/|mean|) for original weights
    nsr_orig = sigma_orig / (np.abs(mu_orig) + 1e-8)
    fig, ax = plt.subplots(figsize=(10, 3))
    _bar_plot(
        ax,
        nsr_orig,
        bias_mask,
        r"$\sigma / |\mu|$",
        "Noise-to-signal ratio — original weights",
    )
    fig.tight_layout()
    fname = os.path.join(figure_dir, "weights_nsr_orig.pdf")
    fig.savefig(fname)
    plt.close(fig)
    print(f"  Saved {fname}")


# ── main ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Post-process a two-stage BNN-chi fluctuation embedding run."
    )
    parser.add_argument(
        "--log_folder",
        default="train_log",
        help="Training log folder name (relative to demo/bnn_chi/mse_two_stages3/). Default: train_log",
    )
    args = parser.parse_args()

    log_folder = os.path.join(_DEMO_DIR, args.log_folder)

    # Read latent dim from saved attributes to build figure path
    with open(os.path.join(log_folder, "model_attributes.pkl"), "rb") as f:
        att = pickle.load(f)
    latent_dim = att["latent_dim"]

    figure_dir = os.path.join(_DEMO_DIR, "Figures", f"{latent_dim}dim")
    mse_log_path = os.path.join(figure_dir, "relative_mse.txt")
    os.makedirs(figure_dir, exist_ok=True)

    # ── load data ─────────────────────────────────────────────────────────────
    print("Loading data ...")
    ds = np.load(DATA_PATH)
    x_scaled = ds["Xtest"][::SUBSAMPLE].astype(np.float32)  # (M, 10)
    y_scaled = ds["Ytest"][::SUBSAMPLE, 0].astype(np.float32)  # (M,)
    M = x_scaled.shape[0]
    print(f"  {M} test points after subsampling.")
    x_physical = inv_scale_input(x_scaled)

    # ── load BNN and encoder ──────────────────────────────────────────────────
    print("Loading BNN posterior ...")
    bnn = BNN_CHI.from_file(POSTERIOR_PATH)
    mu_t = bnn.posterior_mu  # (1501,)
    sigma_t = bnn.posterior_sigma  # (1501,)

    print("Loading embedding model ...")
    enc_model = make_model(log_folder)

    # ── sample weights ────────────────────────────────────────────────────────
    print(f"Sampling {N_WEIGHT_SAMPLES} weight vectors ...")
    w_samples = bnn.sample_weights(N_WEIGHT_SAMPLES)  # (N, 1501)

    # ── predictions with original weights ─────────────────────────────────────
    print("BNN forward — original weights ...")
    preds_orig = _preds_physical(bnn, x_scaled, w_samples)  # (N, M)

    # ── encode -> decode -> BNN forward ─────────────────────────────────────────
    print("Encoding + decoding weight fluctuations ...")
    w_decoded_np = _decode_weights(
        enc_model, w_samples, mu_t, sigma_t
    )  # (N, 1501)
    w_decoded_t = torch.from_numpy(w_decoded_np.astype(np.float32))

    print("BNN forward — decoded weights ...")
    preds_dec = _preds_physical(bnn, x_scaled, w_decoded_t)  # (N, M)

    mean_orig = preds_orig.mean(axis=0)  # (M,)
    std_orig = preds_orig.std(axis=0)
    mean_dec = preds_dec.mean(axis=0)
    std_dec = preds_dec.std(axis=0)

    # ── std diagnostic ────────────────────────────────────────────────────────
    diagnose_std(std_orig, std_dec, figure_dir)

    # ── parity plots ──────────────────────────────────────────────────────────
    print("Parity plots ...")
    mse_lines = []
    plot_parity_mean(mean_orig, mean_dec, figure_dir, mse_lines)
    plot_parity_std(std_orig, std_dec, figure_dir, mse_lines)

    with open(mse_log_path, "w") as f:
        f.write("\n".join(mse_lines) + "\n")
    print(f"  Saved {mse_log_path}")

    # ── conditional average plots ─────────────────────────────────────────────
    print("Conditional average plots ...")
    plot_conditional_averages(x_physical, preds_orig, preds_dec, figure_dir)

    # ── weight-space bar plots ─────────────────────────────────────────────────
    print("Weight bar plots ...")
    bias_mask = _make_bias_mask()

    # Original distribution: directly from BNN posterior arrays
    mu_orig = bnn.posterior_mu.numpy()  # (1501,)
    sigma_orig = bnn.posterior_sigma.numpy()  # (1501,)

    # Decoded distribution: empirical mean/std over N decoded samples
    mu_dec = w_decoded_np.mean(axis=0)  # (1501,)
    sigma_dec = w_decoded_np.std(axis=0)  # (1501,)

    plot_weight_bars(
        mu_orig, sigma_orig, mu_dec, sigma_dec, bias_mask, figure_dir
    )

    print("Done.")


if __name__ == "__main__":
    main()
