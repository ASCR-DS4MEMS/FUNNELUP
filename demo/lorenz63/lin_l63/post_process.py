import os
import pickle

import numpy as np
import torch
from embedding import make_input_parameters, make_posterior
from prettyPlot.plotting import *
from sklearn.model_selection import train_test_split
from utils import make_model

from funnelup.functions.lorenz63 import LinearLorenz63_RHS, NonLinearLorenz63_RHS
from funnelup.functions.polynomial import Poly_RHS
from funnelup.functions.sa import SpalartAllmaras_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from funnelup.model.functional_encoder import FunctionalParametersEncoder
from funnelup.utils.torch_utils import load_model


def plot_loss(log_folder="train_log"):
    os.makedirs("Figures", exist_ok=True)
    filename = os.path.join(log_folder, "test_loss.csv")
    vals = np.loadtxt(filename, delimiter=";", skiprows=1)
    fig = plt.figure()
    plt.plot(
        vals[:, 0], vals[:, 1], color="k", linewidth=3, label="total_loss"
    )
    ax = plt.gca()
    ax.set_yscale("log")
    pretty_labels("step", "loss", fontname="Times", fontsize=16, grid=False)
    pretty_legend(fontname="Times", fontsize=16)
    plt.savefig(os.path.join("Figures", "loss.png"))
    plt.close()


def plot_pdf_encoded(model):
    os.makedirs("Figures", exist_ok=True)
    posterior = make_posterior()
    encoded = model.encoder(torch.Tensor(posterior)).detach().numpy()
    decoded = (
        model.decoder(model.encoder(torch.Tensor(posterior))).detach().numpy()
    )
    amp_enc = encoded.max() - encoded.min()
    min_enc = encoded.min()
    max_enc = encoded.max()
    enc_w = {}
    assert encoded.shape[1] == 1
    for n in [4, 8, 16, 32, 64, 128]:
        w = np.linspace(min_enc - amp_enc * 0.1, max_enc + amp_enc * 0.1, n)
        dec_w = model.decoder(torch.Tensor(w.reshape(-1, 1))).detach().numpy()
        enc_w[f"w_{n}"] = w
        enc_w[f"dec_w_{n}"] = dec_w

    fig = plt.figure()
    plt.hist(encoded, bins=30)
    pretty_labels("P'", "", fontname="Times", fontsize=16, grid=False)
    plt.savefig("Figures/encoded_hist.png")
    plt.savefig("Figures/encoded_hist.pdf")
    plt.close()

    os.makedirs("output", exist_ok=True)
    np.savez(
        "output/encoded_function_param.npz",
        encoded=encoded,
        decoded=decoded,
        orig=posterior,
        **enc_w,
    )


def get_pdf_encoded(model):
    posterior = make_posterior()
    encoded = model.encoder(torch.Tensor(posterior)).detach().numpy()
    return np.mean(encoded), np.std(encoded)


def model_eval(model, independent=False):
    """If independent, the generated ensemble encodes-decodes posterior
    samples disjoint from the true ensemble, so moment comparisons measure
    the distribution match rather than a paired reconstruction."""
    posterior_all = make_posterior()
    posterior = posterior_all[:100]
    gen_input = posterior_all[100:200] if independent else posterior
    gen_decoded = model.decoder(model.encoder(torch.Tensor(gen_input)))

    # This is the normal approximztion
    # encoded = model.encoder(torch.Tensor(posterior)).detach().numpy()
    # mean_encoded = np.mean(encoded, axis=0)
    # std_encoded = np.std(encoded, axis=0)
    # gen_encoded = np.random.normal(
    #    mean_encoded, std_encoded, size=(10000, model.latent_dim)
    # )
    # gen_decoded = model.decoder(torch.Tensor(gen_encoded).float())

    rhs_func = LinearLorenz63_RHS()
    input_parameters = make_input_parameters()
    values = rhs_func.forward(
        gen_decoded,
        torch.Tensor(input_parameters[:1000, :]),
    )
    true_values = rhs_func.forward(
        torch.Tensor(posterior),
        torch.Tensor(input_parameters[:1000, :]),
    )
    return (
        torch.Tensor(input_parameters[:1000, :]).numpy(),
        values.detach().numpy(),
        true_values.numpy(),
    )


def plot_functions(model):
    from utils import conditional_average

    os.makedirs("Figures", exist_ok=True)

    x_val, gen_values, true_values = model_eval(model, independent=True)
    gen_mean = np.mean(gen_values, axis=0)
    gen_std = np.std(gen_values, axis=0)
    true_mean = np.mean(true_values, axis=0)
    true_std = np.std(true_values, axis=0)
    input_coord_name = [
        "y",
    ]  # Input Parameters order

    nbins = 32
    fig, axes = plt.subplots(
        1,
        max(x_val.shape[1] // 2, 1),
        figsize=(x_val.shape[1] * 8 // 2, 3 * 2),
    )
    try:
        axes = axes.flatten()
    except:
        pass
    for i in range(x_val.shape[1]):
        gen_mean_x_cond, gen_mean_y_cond = conditional_average(
            x_val[:, i], gen_mean, nbins=nbins
        )
        gen_std_x_cond, gen_std_y_cond = conditional_average(
            x_val[:, i], gen_std, nbins=nbins
        )
        true_mean_x_cond, true_mean_y_cond = conditional_average(
            x_val[:, i], true_mean, nbins=nbins
        )
        true_std_x_cond, true_std_y_cond = conditional_average(
            x_val[:, i], true_std, nbins=nbins
        )
        try:
            ax = axes[i]
        except:
            ax = axes
        ax.plot(
            true_mean_x_cond,
            true_mean_y_cond,
            linewidth=6,
            color="b",
            label="true",
        )
        ax.plot(
            true_mean_x_cond,
            true_mean_y_cond + true_std_y_cond,
            "--",
            linewidth=6,
            color="b",
        )
        ax.plot(
            true_mean_x_cond,
            true_mean_y_cond - true_std_y_cond,
            "--",
            linewidth=6,
            color="b",
        )
        ax.plot(
            gen_mean_x_cond,
            gen_mean_y_cond,
            linewidth=3,
            color="k",
            label="generated",
        )
        ax.plot(
            gen_mean_x_cond,
            gen_mean_y_cond + gen_std_y_cond,
            "--",
            linewidth=3,
            color="k",
        )
        ax.plot(
            gen_mean_x_cond,
            gen_mean_y_cond - gen_std_y_cond,
            "--",
            linewidth=3,
            color="k",
        )
        pretty_labels(
            "",
            "",
            fontname="Times",
            fontsize=16,
            grid=False,
            title=input_coord_name[i],
            ax=ax,
        )
        if i == 0:
            pretty_legend(fontname="Times", fontsize=16, ax=ax)
    plt.savefig(f"Figures/moment.png")
    plt.savefig(f"Figures/moment.pdf")
    plt.close()

    # fig = plt.figure()
    # x_true_mean_cond, y_true_cond = conditional_average(x_val[:,i], true_values[:,
    # plt.plot(
    #    x, np.mean(true_func, axis=0), linewidth=3, color="b", label="true"
    # )
    # plt.plot(
    #    x,
    #    np.std(true_func, axis=0) + np.mean(true_func, axis=0),
    #    "--",
    #    linewidth=3,
    #    color="b",
    # )
    # plt.plot(
    #    x,
    #    -np.std(true_func, axis=0) + np.mean(true_func, axis=0),
    #    "--",
    #    linewidth=3,
    #    color="b",
    # )

    # plt.plot(
    #    x_val,
    #    np.mean(model_val, axis=0),
    #    linewidth=3,
    #    color="k",
    #    label="generated",
    # )
    # plt.plot(
    #    x,
    #    np.std(model_val, axis=0) + np.mean(model_val, axis=0),
    #    "--",
    #    linewidth=3,
    #    color="k",
    # )
    # plt.plot(
    #    x,
    #    -np.std(model_val, axis=0) + np.mean(model_val, axis=0),
    #    "--",
    #    linewidth=3,
    #    color="k",
    # )

    # pretty_labels("x", "value", fontname="Times", fontsize=16, grid=False)
    # pretty_legend(fontname="Times", fontsize=16)
    # os.makedirs("Figures", exist_ok=True)
    # plt.savefig("Figures/mom_eval.png")
    # plt.savefig("Figures/mom_eval.pdf")


def plot_parity(model):
    os.makedirs("Figures", exist_ok=True)

    x_val, gen_values, true_values = model_eval(model)
    fig = plt.figure()
    plt.plot(
        true_values.flatten(),
        gen_values.flatten(),
        "o",
        color="grey",
        alpha=0.1,
    )
    plt.plot(
        np.linspace(true_values.min(), true_values.max(), 100),
        np.linspace(true_values.min(), true_values.max(), 100),
        "--",
        color="k",
        linewidth=3,
    )
    pretty_labels(
        "True",
        "Generated",
        fontname="Times",
        fontsize=16,
        grid=False,
    )
    plt.savefig(f"Figures/parity.png")
    plt.savefig(f"Figures/parity.pdf")
    plt.close()


def plot_new_posterior(model):
    import corner

    os.makedirs("Figures", exist_ok=True)
    posterior = make_posterior()
    encoded = model.encoder(torch.Tensor(posterior))
    decoded = model.decoder(encoded).detach().numpy()
    param_names = [
        r"$w_1$",
        r"$w_2$",
    ]

    # Corner plot
    ranges = []
    for ipar, name in enumerate(param_names):
        ranges.append(
            (
                posterior[:, ipar].min(),
                posterior[:, ipar].max(),
            )
        )
    ranges_dec = []
    for ipar, name in enumerate(param_names):
        ranges_dec.append(
            (
                decoded[:, ipar].min(),
                decoded[:, ipar].max(),
            )
        )

    # Main figure with 1×2 “slots”
    fig = plt.figure(figsize=(20, 10))
    subfigs = fig.subfigures(1, 2, wspace=0.08)
    plt.rcParams["font.family"] = "Times"
    # Left corner plot
    # ax_left = subfigs[0].subplots(3, 3)  # for 3-D corner plot
    corner.corner(
        posterior,
        truths=None,
        labels=param_names,
        bins=50,
        range=ranges,
        fig=subfigs[0],
        fontsize=20,
    )
    # Right corner plot
    # ax_right = subfigs[1].subplots(3, 3)
    corner.corner(
        decoded,
        truths=None,
        labels=param_names,
        bins=50,
        range=ranges_dec,
        fig=subfigs[1],
        fontsize=20,
    )
    for sf in subfigs:
        for ax in sf.axes:
            # Tick size
            ax.tick_params(labelsize=15)

            # Only end ticks
            if len(ax.get_xticks()) > 0:
                xt = ax.get_xticks()
                ax.set_xticks([xt[0], xt[-1]])
            if len(ax.get_yticks()) > 0:
                yt = ax.get_yticks()
                ax.set_yticks([yt[0], yt[-1]])

            # Larger x/y labels
            if ax.get_xlabel():
                ax.set_xlabel(ax.get_xlabel(), fontsize=20)
            if ax.get_ylabel():
                ax.set_ylabel(ax.get_ylabel(), fontsize=20)

            # Larger diagonal text (titles)
            if ax.get_title():
                ax.set_title(ax.get_title(), fontsize=20)

    plt.savefig(f"Figures/moments_comp.png")
    plt.savefig(f"Figures/moments_comp.pdf")
    plt.close()


if __name__ == "__main__":
    model = make_model("train_log")
    plot_loss("train_log")
    plot_pdf_encoded(model)
    plot_functions(model)
    plot_new_posterior(model)
    plot_parity(model)
