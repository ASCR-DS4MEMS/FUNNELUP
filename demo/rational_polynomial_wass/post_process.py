import os
import pickle

import numpy as np
import torch
from embedding import make_posterior
from prettyPlot.plotting import *
from sklearn.model_selection import train_test_split

from funnelup.functions.rational_polynomial import RationalPoly_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from funnelup.model.functional_encoder import FunctionalParametersEncoder
from funnelup.utils.torch_utils import load_model


def make_model(log_folder):
    with open(os.path.join(log_folder, "model_attributes.pkl"), "rb") as f:
        att = pickle.load(f)
    model = FunctionalParametersEncoder(
        data_dim=att["data_dim"],
        latent_dim=att["latent_dim"],
        hidden_units=att["hidden_units"],
        activation_name=att["activation_name"],
        final_activation_name=att["final_activation_name"],
    )
    model = load_model(model, os.path.join(log_folder, "model_final.pt"))
    return model


def plot_pdf_encoded(model):
    os.makedirs("Figures", exist_ok=True)
    posterior = make_posterior(model.data_dim)
    encoded = model.encoder(torch.Tensor(posterior)).detach().numpy()
    fig = plt.figure()
    plt.hist(encoded)
    plt.savefig("Figures/encoded_hist.png")
    plt.savefig("Figures/encoded_hist.pdf")
    plt.close()


def get_pdf_encoded(model):
    posterior = make_posterior(model.data_dim)
    encoded = model.encoder(torch.Tensor(posterior)).detach().numpy()
    return np.mean(encoded), np.std(encoded)


def model_eval(model):
    mean_encoded, std_encoded = get_pdf_encoded(model)
    gen_encoded = np.random.normal(
        mean_encoded, std_encoded, size=(10000, model.latent_dim)
    )
    gen_decoded = model.decoder(torch.Tensor(gen_encoded).float())
    rational_polynomial = RationalPoly_RHS()
    values = rational_polynomial.forward(
        gen_decoded,
        torch.Tensor(np.linspace(0.3, 1, 100).reshape(-1, 1)).float(),
    )
    return np.linspace(0.3, 1, 100), values.detach().numpy()


def plot_functions(model):
    x_val, model_val = model_eval(model)
    fig = plt.figure()
    x = np.linspace(0.3, 1, 100)
    post_params = make_posterior(model.data_dim)
    fig = plt.figure()
    true_func = []
    for i in range(min(post_params.shape[0], 1000)):
        true_func.append(
            (post_params[i, 0] * x**6 + 1)
            / (post_params[i, 0] * x**6 + post_params[i, 1] * x**6)
        )
    true_func = np.array(true_func)

    for i in range(min(post_params.shape[0], 1000)):
        plt.plot(x, true_func[i, :], color="b", alpha=0.2)
    plt.plot(x, true_func[0, :], color="b", alpha=0.2, label="true functions")
    for i in range(min(model_val.shape[0], 1000)):
        plt.plot(x_val, model_val[i, :], color="k", alpha=0.2)
    plt.plot(
        x_val,
        model_val[0, :],
        color="k",
        alpha=0.2,
        label="generated functions",
    )
    pretty_labels("x", "value", fontname="Times", fontsize=16, grid=False)
    pretty_legend(fontname="Times", fontsize=16)
    os.makedirs("Figures", exist_ok=True)
    plt.savefig("Figures/samples_eval.png")
    plt.savefig("Figures/samples_eval.pdf")
    plt.close()

    fig = plt.figure()
    plt.plot(
        x, np.mean(true_func, axis=0), linewidth=3, color="b", label="true"
    )
    plt.plot(
        x,
        np.std(true_func, axis=0) + np.mean(true_func, axis=0),
        "--",
        linewidth=3,
        color="b",
    )
    plt.plot(
        x,
        -np.std(true_func, axis=0) + np.mean(true_func, axis=0),
        "--",
        linewidth=3,
        color="b",
    )

    plt.plot(
        x_val,
        np.mean(model_val, axis=0),
        linewidth=3,
        color="k",
        label="generated",
    )
    plt.plot(
        x,
        np.std(model_val, axis=0) + np.mean(model_val, axis=0),
        "--",
        linewidth=3,
        color="k",
    )
    plt.plot(
        x,
        -np.std(model_val, axis=0) + np.mean(model_val, axis=0),
        "--",
        linewidth=3,
        color="k",
    )

    pretty_labels("x", "value", fontname="Times", fontsize=16, grid=False)
    pretty_legend(fontname="Times", fontsize=16)
    os.makedirs("Figures", exist_ok=True)
    plt.savefig("Figures/mom_eval.png")
    plt.savefig("Figures/mom_eval.pdf")


if __name__ == "__main__":
    model = make_model("train_log")
    plot_pdf_encoded(model)
    plot_functions(model)
