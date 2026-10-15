import os

import numpy as np
import seaborn as sns
from prettyPlot.plotting import *
from prettyPlot.progressBar import print_progress_bar
from scipy.interpolate import CubicSpline

from funnelup.simulators.lorenz63 import Linear_L63_Simulator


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
        title=r"x(10)",
        ax=axes[0],
        fontname=fontname,
        fontsize=fontsize,
        grid=False,
    )
    pretty_labels(
        "",
        "",
        title=r"y(10)",
        ax=axes[1],
        fontname=fontname,
        fontsize=fontsize,
        grid=False,
    )
    pretty_labels(
        "",
        "",
        title=r"z(10)",
        ax=axes[2],
        fontname=fontname,
        fontsize=fontsize,
        grid=False,
    )
    plt.tight_layout()
    plt.show()


def propagate_uncertainty(n=1000):
    encoding = np.load("output/encoded_function_param.npz")
    w_enc = encoding[f"w_{n}"]
    w_dec = encoding[f"dec_w_{n}"]

    from funnelup.simulators.lorenz63 import Linear_L63_Simulator

    sim = Linear_L63_Simulator()
    qoi = []
    print_progress_bar(
        0,
        n,
        prefix=f"Sim 0 / {n} ",
        suffix="Complete",
        length=50,
    )
    for isim in range(n):
        w1 = w_dec[isim, 0]
        w2 = w_dec[isim, 1]
        qoi.append(sim.compute_qoi(w1, w2))
        print_progress_bar(
            isim + 1,
            n,
            prefix=f"Sim {isim+1} / {n} ",
            suffix="Complete",
            length=50,
        )
    return w_enc, np.array(qoi)


def make_surrogate(inp, qoi, plot_name=None):
    os.makedirs("Figures", exist_ok=True)
    cs1 = CubicSpline(inp, qoi[:, 0])
    cs2 = CubicSpline(inp, qoi[:, 1])
    cs3 = CubicSpline(inp, qoi[:, 2])
    fig = plt.figure()
    inp_int = np.linspace(inp.min(), inp.max(), 100)
    plt.plot(inp, qoi[:, 0], "x", markersize=5, color="k", label="qoi1")
    plt.plot(inp_int, cs1(inp_int), color="k")
    plt.plot(inp, qoi[:, 1], "x", markersize=5, color="b", label="qoi2")
    plt.plot(inp_int, cs2(inp_int), color="b")
    plt.plot(inp, qoi[:, 2], "x", markersize=5, color="r", label="qoi3")
    plt.plot(inp_int, cs3(inp_int), color="r")
    if plot_name is not None:
        pretty_labels("w", "", fontname="Times", fontsize=15, grid=False)
        pretty_legend(fontname="Times", fontsize=15)
        plt.savefig(f"Figures/surr_{plot_name}.pdf")
    plt.close()
    return [cs1, cs2, cs3]


if __name__ == "__main__":
    for n_sim in [4, 8, 16, 32, 64, 128]:
        w, qoi = propagate_uncertainty(n=n_sim)
        cs = make_surrogate(w, qoi, plot_name=str(n_sim))
        n_prop = 10000
        qoi = np.zeros((n_prop, 3))
        w = np.load("output/encoded_function_param.npz")["encoded"]
        for i in range(10000):
            qoi[i, 0] = cs[0](w[i])[0][0]
            qoi[i, 1] = cs[1](w[i])[0][0]
            qoi[i, 2] = cs[2](w[i])[0][0]

        np.save(f"output/qoi_embedded_{n_sim}.npy", qoi)
