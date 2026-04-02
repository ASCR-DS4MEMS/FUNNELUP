import numpy as np
import seaborn as sns
from prettyPlot.plotting import *
from prettyPlot.progressBar import print_progress_bar


def plot_pdf(
    values,
    values_embedded4,
    values_embedded16,
    values_embedded64,
    bandwidth=None,
):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
    fontsize = 15
    fontname = "Times"
    sns.kdeplot(values[:, 0], color="black", ax=axes[0], label="Brute")
    sns.kdeplot(values[:, 1], color="black", ax=axes[1])
    sns.kdeplot(values[:, 2], color="black", ax=axes[2])

    sns.kdeplot(
        values_embedded4[:, 0],
        color="blue",
        linestyle="--",
        ax=axes[0],
        label="Embedded 4",
    )
    sns.kdeplot(
        values_embedded4[:, 1], color="blue", linestyle="--", ax=axes[1]
    )
    sns.kdeplot(
        values_embedded4[:, 2], color="blue", linestyle="--", ax=axes[2]
    )

    sns.kdeplot(
        values_embedded16[:, 0],
        color="blue",
        linestyle="-.",
        ax=axes[0],
        label="Embedded 16",
    )
    sns.kdeplot(
        values_embedded16[:, 1], color="blue", linestyle="-.", ax=axes[1]
    )
    sns.kdeplot(
        values_embedded16[:, 2], color="blue", linestyle="-.", ax=axes[2]
    )

    sns.kdeplot(
        values_embedded64[:, 0], color="blue", ax=axes[0], label="Embedded 64"
    )
    sns.kdeplot(values_embedded64[:, 1], color="blue", ax=axes[1])
    sns.kdeplot(values_embedded64[:, 2], color="blue", ax=axes[2])

    pretty_labels(
        "",
        "",
        title=r"Shock location",
        ax=axes[0],
        fontname=fontname,
        fontsize=fontsize,
        grid=False,
    )
    pretty_labels(
        "",
        "",
        title=r"Shock slope",
        ax=axes[1],
        fontname=fontname,
        fontsize=fontsize,
        grid=False,
    )
    pretty_labels(
        "",
        "",
        title=r"U(0.25)",
        ax=axes[2],
        fontname=fontname,
        fontsize=fontsize,
        grid=False,
    )
    pretty_legend(ax=axes[0])
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    qoi_brute = np.load("output/qoi_brute.npy")
    qoi_embedded4 = np.load("output/qoi_embedded_4.npy")
    qoi_embedded16 = np.load("output/qoi_embedded_16.npy")
    qoi_embedded64 = np.load("output/qoi_embedded_64.npy")
    plot_pdf(qoi_brute, qoi_embedded4, qoi_embedded16, qoi_embedded64)
