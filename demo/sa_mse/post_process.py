import os
import pickle

import numpy as np
import torch
from embedding import make_input_parameters, make_posterior
from prettyPlot.plotting import *
from sklearn.model_selection import train_test_split

from funnelup.functions.polynomial import Poly_RHS
from funnelup.functions.sa_noU import SpalartAllmarasNoU_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from funnelup.model.functional_encoder import FunctionalParametersEncoder
from funnelup.utils.torch_utils import load_model


def read_test_loss(log_folder="train_log"):
    filename = os.path.join(log_folder, "test_loss.csv")
    vals = np.loadtxt(filename, delimiter=";", skiprows=1)
    best_ind = np.argmin(vals[:, 1])
    if best_ind == vals.shape[0] - 1:
        return "final"
    else:
        return vals[best_ind, 0]


def get_model_it(log_folder):
    filenames = os.listdir(log_folder)
    iterations = []
    for filename in filenames:
        if (
            filename.startswith("model_")
            and filename.endswith(".pt")
            and "final" not in filename
        ):
            ind_end = filename.index(".pt")
            ind_start = 6
            iterations.append(int(filename[ind_start:ind_end]))
    return np.array(iterations)


def find_best_model_file(log_folder="train_log"):
    best_iter = read_test_loss(log_folder)
    if best_iter == "final":
        return os.path.join(log_folder, "model_final.pt")
    else:
        iterations = get_model_it(log_folder)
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
        final_activation_name=att["final_activation_name"],
        min_bounds=att["min_bounds"],
        max_bounds=att["max_bounds"],
    )
    model_path = find_best_model_file(log_folder)
    model = load_model(model, model_path)
    return model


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
    fig = plt.figure()
    plt.hist(encoded, bins=30)
    pretty_labels("P'", "", fontname="Times", fontsize=16, grid=False)
    plt.savefig("Figures/encoded_hist.png")
    plt.savefig("Figures/encoded_hist.pdf")
    plt.close()


def get_pdf_encoded(model):
    posterior = make_posterior()
    encoded = model.encoder(torch.Tensor(posterior)).detach().numpy()
    return np.mean(encoded), np.std(encoded)


# def model_eval(model):
#    mean_encoded, std_encoded = get_pdf_encoded(model)
#    gen_encoded = np.random.normal(
#        mean_encoded, std_encoded, size=(10000, model.latent_dim)
#    )
#    gen_decoded = model.decoder(torch.Tensor(gen_encoded).float())
#    rhs_func = SpalartAllmaras_RHS(Re_tau_round=5200)
#    input_parameters = make_input_parameters()
#    values = rhs_func.forward(
#        gen_decoded,
#        torch.Tensor(input_parameters[:10000, :]),
#    )
#    posterior = make_posterior()[:10000, :]
#    true_values = rhs_func.forward(
#        torch.Tensor(posterior),
#        torch.Tensor(input_parameters[:10000, :]),
#    )
#    breakpoint()
#    return (
#        torch.Tensor(input_parameters[:10000, :]).numpy(),
#        values.detach().numpy(),
#        true_values.numpy(),
#    )


def model_eval(model, n_func_par=10000, n_input_par=10000, independent=False):
    """If independent, the generated ensemble encodes-decodes posterior
    samples disjoint from the true ensemble, so moment comparisons measure
    the distribution match rather than a paired reconstruction."""
    posterior_all = make_posterior()
    posterior = posterior_all[:n_func_par, :]
    if independent:
        assert posterior_all.shape[0] >= 2 * n_func_par
        gen_input = posterior_all[n_func_par : 2 * n_func_par, :]
    else:
        gen_input = posterior
    gen_decoded = model.decoder(model.encoder(torch.Tensor(gen_input)))

    # This is the normal approximztion
    # encoded = model.encoder(torch.Tensor(posterior)).detach().numpy()
    # mean_encoded = np.mean(encoded, axis=0)
    # std_encoded = np.std(encoded, axis=0)
    # gen_encoded = np.random.normal(
    #    mean_encoded, std_encoded, size=(10000, model.latent_dim)
    # )
    # gen_decoded = model.decoder(torch.Tensor(gen_encoded).float())

    rhs_func = SpalartAllmarasNoU_RHS(Re_tau_round=5200)
    input_parameters = make_input_parameters()[:n_input_par, :]
    values = rhs_func.forward(
        gen_decoded,
        torch.Tensor(input_parameters),
    )
    true_values = rhs_func.forward(
        torch.Tensor(posterior),
        torch.Tensor(input_parameters),
    )
    return (
        torch.Tensor(input_parameters).numpy(),
        values.detach().numpy(),
        true_values.numpy(),
    )


def plot_parity(model, n_func_par=10000, n_input_par=10000):
    os.makedirs("Figures", exist_ok=True)

    x_val, gen_values, true_values = model_eval(
        model, n_func_par=n_func_par, n_input_par=n_input_par
    )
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


def plot_functions(model):
    from utils import conditional_average

    os.makedirs("Figures", exist_ok=True)

    x_val, gen_values, true_values = model_eval(model, independent=True)
    gen_mean = np.mean(gen_values, axis=0)
    gen_std = np.std(gen_values, axis=0)
    true_mean = np.mean(true_values, axis=0)
    true_std = np.std(true_values, axis=0)
    input_coord_name = [
        r"$\frac{dU}{dy}$",
        r"$\widetilde{\nu}$",
        "y",
        r"$\frac{d\nu}{dy}$",
        r"$\frac{d^2\nu}{dy^2}$",
    ]  # Input Parameters order
    nbins = 32
    fig, axes = plt.subplots(
        2, x_val.shape[1] // 2 + 1, figsize=(x_val.shape[1] * 4 // 2, 3 * 2)
    )
    axes = axes.flatten()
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
        axes[i].plot(
            true_mean_x_cond,
            true_mean_y_cond,
            linewidth=6,
            color="b",
            label="true",
        )
        axes[i].plot(
            true_mean_x_cond,
            true_mean_y_cond + true_std_y_cond,
            "--",
            linewidth=6,
            color="b",
        )
        axes[i].plot(
            true_mean_x_cond,
            true_mean_y_cond - true_std_y_cond,
            "--",
            linewidth=6,
            color="b",
        )
        axes[i].plot(
            gen_mean_x_cond,
            gen_mean_y_cond,
            linewidth=3,
            color="k",
            label="generated",
        )
        axes[i].plot(
            gen_mean_x_cond,
            gen_mean_y_cond + gen_std_y_cond,
            "--",
            linewidth=3,
            color="k",
        )
        axes[i].plot(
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
            ax=axes[i],
        )
        if i == 0:
            pretty_legend(fontname="Times", fontsize=16, ax=axes[i])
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


def plot_new_posterior(model):
    import corner

    os.makedirs("Figures", exist_ok=True)
    posterior = make_posterior()
    encoded = model.encoder(torch.Tensor(posterior))
    decoded = model.decoder(encoded).detach().numpy()
    param_names = [
        r"$\sigma_v$",
        r"$c_{b,1}$",
        r"$c_{b,2}$",
        r"$c_{w,2}$",
        r"$c_{w,3}$",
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
    # for ipar, name in enumerate(param_names):
    #    ranges_dec.append(
    #        (
    #            decoded[:, ipar].min(),
    #            decoded[:, ipar].max(),
    #        )
    #    )
    for ipar, name in enumerate(param_names):
        ranges_dec.append(
            (
                model.min_bounds[ipar],
                model.max_bounds[ipar],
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

    np.save("Figures/samples_decoded.npy", decoded)
    np.save("Figures/samples_encoded.npy", encoded.detach().cpu().numpy())
    np.save("Figures/samples_orig.npy", posterior)
    plt.savefig(f"Figures/moments_comp.png")
    plt.savefig(f"Figures/moments_comp.pdf")
    plt.close()


if __name__ == "__main__":
    model = make_model("train_log")
    plot_loss("train_log")
    plot_pdf_encoded(model)
    plot_functions(model)
    plot_new_posterior(model)
    plot_parity(model, n_func_par=1000, n_input_par=1000)
