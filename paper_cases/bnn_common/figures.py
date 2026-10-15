import os

import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from prettyPlot.plotting import plt, pretty_labels, pretty_legend

from paper_cases.bnn_common.parameters import INPUT_NAMES
from funnelup import logger
from funnelup.utils.conditional_average import conditional_average

# Number of bins of the conditional averages (demo/bnn_chi: 250, too noisy
# for 100k inputs)
N_BINS = 50
LABEL_COLORS = {"kernel": "tab:red", "bias": "tab:blue", "w_ale": "tab:green"}


def save_figure(fig, figures_path: str, stem: str):
    """Save a figure as pdf and png, then close it."""
    os.makedirs(figures_path, exist_ok=True)
    for extension in ["pdf", "png"]:
        figure_file = os.path.join(figures_path, f"{stem}.{extension}")
        fig.savefig(figure_file, bbox_inches="tight")
        logger.info(f"Saved {figure_file}")
    plt.close(fig)


MOMENT_LABELS = {"mean": r"$E_\xi[\chi]$", "std": r"$\sigma_\xi[\chi]$"}
# Names of the embedding methods in the paper (tables and figures), in the
# order of the paper tables
METHOD_LABELS = {
    "mse": "NUE",
    "as_mean": "AS-Mean",
    "as_mse": "AS-MSE",
    "nsr": "NSR",
    "snr": "SNR",
}


def parity_panel(
    ax,
    original: np.ndarray,
    embedded: np.ndarray,
    low: float,
    high: float,
    moment: str,
    title: str | None = None,
):
    """One parity panel of a moment of chi over xi, one point per input
    (hexbin, log counts), on [low, high] in both directions."""
    ax.hexbin(
        original,
        embedded,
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
        f"{MOMENT_LABELS[moment]}, original",
        f"{MOMENT_LABELS[moment]}, embedded",
        title=title,
        ax=ax,
        grid=False,
        fontname="Times",
    )


def plot_parity(original: dict, embedded: dict, figures_path: str, stem: str):
    """Parity of the mean and of the standard deviation of chi over xi, one
    point per input (hexbin, log counts)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, moment in zip(axes, ["mean", "std"]):
        low = min(original[moment].min(), embedded[moment].min())
        high = max(original[moment].max(), embedded[moment].max())
        parity_panel(ax, original[moment], embedded[moment], low, high, moment)
    save_figure(fig, figures_path, stem)


def plot_parity_methods(
    original: np.ndarray,
    embedded: dict,
    moment: str,
    figures_path: str,
    stem: str,
):
    """Parity of one moment of chi over xi for several methods side by side
    (one panel per method, same axes).

    Parameters
    ----------
    original : np.ndarray
        Moment of the original model at each input, shape (n_x,).
    embedded : dict
        Panel title (method name) -> moment of the embedded model at each
        input, shape (n_x,).
    moment : str
        ``mean`` or ``std``.
    figures_path, stem : str
        Folder and name of the figure files.
    """
    low = min([original.min()] + [v.min() for v in embedded.values()])
    high = max([original.max()] + [v.max() for v in embedded.values()])
    fig, axes = plt.subplots(
        1, len(embedded), figsize=(5.5 * len(embedded), 5)
    )
    for ax, (title, values) in zip(np.atleast_1d(axes), embedded.items()):
        parity_panel(ax, original, values, low, high, moment, title=title)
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
                MOMENT_LABELS[moment],
                ax=ax,
                grid=False,
                fontname="Times",
            )
        pretty_legend(ax=axes[0, 0], fontname="Times")
        fig.tight_layout()
        save_figure(fig, figures_path, f"{stem}_{moment}")


def bar_panel(
    ax,
    values: np.ndarray,
    labels: np.ndarray,
    ylabel: str,
    fontsize: int = 14,
    bar_edge_linewidth: float = 0.0,
    max_ticks: int | None = None,
):
    """Draw one bar per parameter, colored by its label (kernel, bias or
    w_ale). bar_edge_linewidth (pt) outlines each bar in its own color,
    which makes it thicker; max_ticks (if not None) limits the number of
    ticks of each axis."""
    colors = [LABEL_COLORS[label] for label in labels]
    ax.bar(
        np.arange(values.shape[0]),
        values,
        color=colors,
        width=1.0,
        edgecolor=colors,
        linewidth=bar_edge_linewidth,
    )
    ax.set_xlim(0, values.shape[0])
    pretty_labels(
        "Parameter index",
        ylabel,
        ax=ax,
        grid=False,
        fontname="Times",
        fontsize=fontsize,
    )
    if max_ticks is not None:
        ax.locator_params(axis="both", nbins=max_ticks)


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

    plot_directions(
        {f"$W_1$, {name}": directions[name][:, 0] for name in directions},
        labels,
        figures_path,
        f"{stem}_directions",
    )


def plot_directions(
    directions: dict,
    labels: np.ndarray,
    figures_path: str,
    stem: str,
    fontsize: int = 14,
    bar_edge_linewidth: float = 0.0,
    max_ticks: int | None = None,
    panel_height: float = 3.0,
    figure_width: float = 12.0,
):
    """Components of directions in parameter space (bars colored by
    parameter label), one panel per direction, stacked vertically.

    Parameters
    ----------
    directions : dict
        Panel y label -> direction, shape (D,).
    labels : np.ndarray
        Label of each parameter (kernel, bias or w_ale), shape (D,).
    figures_path, stem : str
        Folder and name of the figure files.
    fontsize : int
        Font size of the labels and tick labels.
    bar_edge_linewidth : float
        Width of the outline of each bar, in its own color (pt); 0: no
        outline.
    max_ticks : int or None
        Maximum number of ticks of each axis; None: matplotlib default.
    panel_height : float
        Height of each panel (inches).
    figure_width : float
        Width of the figure (inches).
    """
    fig, axes = plt.subplots(
        len(directions),
        1,
        figsize=(figure_width, panel_height * len(directions)),
    )
    for ax, name in zip(np.atleast_1d(axes), directions):
        bar_panel(
            ax,
            directions[name],
            labels,
            name,
            fontsize=fontsize,
            bar_edge_linewidth=bar_edge_linewidth,
            max_ticks=max_ticks,
        )
    fig.tight_layout()
    save_figure(fig, figures_path, stem)
