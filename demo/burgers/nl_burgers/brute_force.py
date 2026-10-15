import os

import numpy as np
import seaborn as sns
from embedding import make_posterior
from prettyPlot.plotting import *
from prettyPlot.progressBar import print_progress_bar

from funnelup.simulators.burgers import NonLinear_Burgers_Simulator


def plot_pdf(values, bandwidth=None):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=False)
    if not isinstance(values, list):
        values = [values]
    fontname = "Times"
    fontsize = 15
    for value in values:
        sns.kdeplot(value[:, 0], ax=axes[0])
        sns.kdeplot(value[:, 1], ax=axes[1])
        sns.kdeplot(value[:, 2], ax=axes[2])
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
    plt.tight_layout()
    plt.show()


def propagate_uncertainty(n=1000):
    qoi = []
    print_progress_bar(
        0,
        n,
        prefix=f"Sim 0 / {n} ",
        suffix="Complete",
        length=50,
    )
    posterior = make_posterior(n)
    sim = NonLinear_Burgers_Simulator()
    for isim in range(n):
        w1 = np.random.uniform(0, 4.0)
        w2 = np.random.uniform(0, 4.0)
        success = False
        try_count = 0
        while (not success) and try_count < 10:
            try:
                qoi_tmp = sim.compute_qoi(w1, w2)
                success = True
            except:
                try_count += 1
                print(f"Retry {try_count}")
        if success:
            qoi.append(qoi_tmp)
        print_progress_bar(
            isim + 1,
            n,
            prefix=f"Sim {isim+1} / {n} ",
            suffix="Complete",
            length=50,
        )
    return np.array(qoi)


if __name__ == "__main__":
    qoi = propagate_uncertainty(n=10000)
    os.makedirs("output", exist_ok=True)
    np.save("output/qoi_brute.npy", qoi)
    # plot_pdf(qoi)
