import os

import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from prettyPlot.plotting import plt, pretty_labels, pretty_legend

from cases.bnn_common.parameters import INPUT_NAMES
from funnelup import logger
from funnelup.utils.conditional_average import conditional_average

# Number of bins of the conditional averages (as in demo/bnn_chi)
N_BINS = 250
LABEL_COLORS = {"kernel": "tab:red", "bias": "tab:blue", "w_ale": "tab:green"}


def save_figure(fig, figures_path: str, stem: str):
    """Save a figure as pdf and png, then close it."""
    os.makedirs(figures_path, exist_ok=True)
    for extension in ["pdf", "png"]:
        figure_file = os.path.join(figures_path, f"{stem}.{extension}")
        fig.savefig(figure_file, bbox_inches="tight")
        logger.info(f"Saved {figure_file}")
    plt.close(fig)


def plot_parity(original: dict, embedded: dict, figures_path: str, stem: str):
    """Parity of the mean and of the standard deviation of chi over xi, one
    point per input (hexbin, log counts)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    labels = {"mean": r"$E_\xi[\chi]$", "std": r"$\sigma_\xi[\chi]$"}
    for ax, moment in zip(axes, ["mean", "std"]):
        low = min(original[moment].min(), embedded[moment].min())
        high = max(original[moment].max(), embedded[moment].max())
        ax.hexbin(
            original[moment],
            embedded[moment],
            bins="log",
            cmap="binary",
            mincnt=1,
            extent=[low, high, low, high],
        )
        ax.plot([low, high], [low, high], "k--", linewidth=1)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
        pretty_labels(
            f"{labels[moment]}, original",
            f"{labels[moment]}, embedded",
            ax=ax,
            grid=False,
            fontname="Times",
        )
    save_figure(fig, figures_path, stem)


def plot_conditional_averages(
    inputs_physical: np.ndarray,
    original: dict,
    embedded: dict,
    figures_path: str,
    stem: str,
):
    """Conditional averages of the mean and of the standard deviation of chi
    over xi, given each input variable: one figure per moment, one panel per
    input."""
    labels = {"mean": r"$E_\xi[\chi]$", "std": r"$\sigma_\xi[\chi]$"}
    for moment in ["mean", "std"]:
        fig, axes = plt.subplots(2, 5, figsize=(20, 7))
        for i_input, ax in enumerate(axes.flatten()):
            variable = inputs_physical[:, i_input]
            bins, average_original = conditional_average(
                variable, original[moment], N_BINS
            )
            _, average_embedded = conditional_average(
                variable, embedded[moment], N_BINS
            )
            ax.plot(bins, average_original, "k-", label="Original")
            ax.plot(bins, average_embedded, "b--", label="Embedded")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            pretty_labels(
                INPUT_NAMES[i_input],
                labels[moment],
                ax=ax,
                grid=False,
                fontname="Times",
            )
        pretty_legend(ax=axes[0, 0], fontname="Times")
        fig.tight_layout()
        save_figure(fig, figures_path, f"{stem}_{moment}")


def bar_panel(ax, values: np.ndarray, labels: np.ndarray, ylabel: str):
    """Draw one bar per parameter, colored by its label (kernel, bias or
    w_ale)."""
    colors = [LABEL_COLORS[label] for label in labels]
    ax.bar(np.arange(values.shape[0]), values, color=colors, width=1.0)
    ax.set_xlim(0, values.shape[0])
    pretty_labels(
        "Parameter index", ylabel, ax=ax, grid=False, fontname="Times"
    )


def kl_gaussian(mu1, sigma1, mu2, sigma2, eps=1e-8):
    """KL(N(mu1, sigma1) || N(mu2, sigma2)), per element."""
    sigma1 = np.maximum(sigma1, eps)
    sigma2 = np.maximum(sigma2, eps)
    return (
        np.log(sigma2 / sigma1)
        + (sigma1**2 + (mu1 - mu2) ** 2) / (2 * sigma2**2)
        - 0.5
    )


def plot_parameter_bars(
    mu: np.ndarray,
    sigma: np.ndarray,
    reconstructed: np.ndarray,
    labels: np.ndarray,
    figures_path: str,
    stem: str,
):
    """Parameter space, as in demo/bnn_chi: mean of p_xi and of the
    reconstructed xi'', per-parameter Gaussian KL(p_xi || xi''), and
    noise-to-signal ratio sigma / |mu| of both."""
    mu_reconstructed = np.mean(reconstructed, axis=0)
    sigma_reconstructed = np.std(reconstructed, axis=0)
    panels = [
        (mu, r"$\mu$, original"),
        (mu_reconstructed, r"$\mu$, embedded"),
        (
            kl_gaussian(mu, sigma, mu_reconstructed, sigma_reconstructed),
            r"KL(original $\|$ embedded)",
        ),
        (sigma / (np.abs(mu) + 1e-8), r"$\sigma / |\mu|$, original"),
        (
            sigma_reconstructed / (np.abs(mu_reconstructed) + 1e-8),
            r"$\sigma / |\mu|$, embedded",
        ),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 3 * len(panels)))
    for ax, (values, ylabel) in zip(axes, panels):
        bar_panel(ax, values, labels, ylabel)
    handles = []
    for label in np.unique(labels):
        handles.append(Patch(color=LABEL_COLORS[label], label=label))
    axes[0].legend(handles=handles, fontsize=8)
    fig.tight_layout()
    save_figure(fig, figures_path, stem)


def plot_active_subspaces(
    eigenvalues: dict,
    directions: dict,
    labels: np.ndarray,
    figures_path: str,
    stem: str,
):
    """Active subspaces: eigenvalue spectrum of every scalarization, and the
    components of the first active direction (bars) of each."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in eigenvalues:
        ax.semilogy(eigenvalues[name], label=name)
    pretty_labels("Index", "Eigenvalue", ax=ax, grid=False, fontname="Times")
    pretty_legend(ax=ax, fontname="Times")
    save_figure(fig, figures_path, f"{stem}_eigenvalues")

    fig, axes = plt.subplots(
        len(directions), 1, figsize=(12, 3 * len(directions))
    )
    for ax, name in zip(np.atleast_1d(axes), directions):
        bar_panel(ax, directions[name][:, 0], labels, f"$W_1$, {name}")
    fig.tight_layout()
    save_figure(fig, figures_path, f"{stem}_directions")
