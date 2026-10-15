import os

import numpy as np
import torch
from data_utils import assemble_data
from prettyPlot.plotting import *
from sklearn.model_selection import train_test_split

from funnelup.functions.sa import SpalartAllmaras_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from funnelup.model.functional_encoder import (
    FunctionalParametersEncoder,
    mse_loss,
)
from funnelup.utils.torch_utils import load_model


def make_posterior():
    return np.load("model_mcmc9/samples.npz")["samples"][:, :5]


def make_input_parameters():
    data_folder = "input_pars"
    input_parameters = assemble_data(
        sols_pickle_filename=os.path.join(data_folder, "sols.pkl"),
        ders_pickle_filename=os.path.join(data_folder, "derivatives.pkl"),
        n_points=768,
        save_data=False,
        save_path=".",
    )
    np.random.shuffle(input_parameters)
    return input_parameters[:50000]


def make_data_input_loader(batch_size=128):
    input_parameters = make_input_parameters()
    X_train, X_test = train_test_split(input_parameters, shuffle=True)
    train_dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(X_train).float()
    )
    test_dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(X_test).float()
    )
    train_data_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    test_data_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    return train_data_loader, test_data_loader


def plot_functions():
    fig = plt.figure()
    x = np.linspace(0, 1, 100)
    post_params = make_posterior()
    fig = plt.figure()
    for i in range(min(post_params.shape[0], 1000)):
        plt.plot(x, np.polyval(post_params[i, :], x), color="b", alpha=0.2)
    pretty_labels("x", "value", fontname="Times", fontsize=16, grid=False)
    os.makedirs("Figures", exist_ok=True)
    plt.savefig("Figures/random_samples.png")
    plt.savefig("Figures/random_samples.pdf")


if __name__ == "__main__":
    posterior = make_posterior()
    func_param_sampler = StochasticParametersSamplerArray(posterior)
    model = FunctionalParametersEncoder(
        data_dim=posterior.shape[1],
        latent_dim=1,
        hidden_units=[128, 64, 32],
        activation_name="tanh",
        loss_fn=mse_loss,
        final_activation_name="bounded",
        min_bounds=torch.Tensor(np.array([0.6, 0.125, -1.0, 0.001, 1.75])),
        max_bounds=torch.Tensor(np.array([1.0, 0.14, 1.0, 0.4, 2.5])),
    )
    train_data_loader, test_data_loader = make_data_input_loader(
        batch_size=256
        # batch_size=10
    )
    # model = load_model(model, os.path.join("train_log_save", "model_20000.pt"))
    model.train_model(
        train_data_loader=train_data_loader,
        num_epochs=40,
        learning_rate=1e-3,
        learning_rate_end=1e-5,
        batch_size_stochastic_parameters=256,
        # batch_size_stochastic_parameters=5,
        functional_rhs=SpalartAllmaras_RHS(Re_tau_round=5200),
        stochastic_parameters_sampler=func_param_sampler,
        test_data_loader=test_data_loader,
        log_folder="train_log",
        log_freq=100,
        save_freq=10000,
        loss_weights=[0.0, 10000.0],
    )
    model.train_model(
        train_data_loader=train_data_loader,
        num_epochs=40,
        learning_rate=1e-5,
        learning_rate_end=1e-5,
        batch_size_stochastic_parameters=256,
        # batch_size_stochastic_parameters=5,
        functional_rhs=SpalartAllmaras_RHS(Re_tau_round=5200, g_clamp_val=1e8),
        stochastic_parameters_sampler=func_param_sampler,
        test_data_loader=test_data_loader,
        log_folder="train_log",
        log_freq=100,
        save_freq=10000,
        loss_weights=[0.0, 10000.0],
    )
    model.train_model(
        train_data_loader=train_data_loader,
        num_epochs=40,
        learning_rate=1e-5,
        learning_rate_end=1e-5,
        batch_size_stochastic_parameters=256,
        # batch_size_stochastic_parameters=5,
        functional_rhs=SpalartAllmaras_RHS(
            Re_tau_round=5200, g_clamp_val=1e12
        ),
        stochastic_parameters_sampler=func_param_sampler,
        test_data_loader=test_data_loader,
        log_folder="train_log",
        log_freq=100,
        save_freq=10000,
        loss_weights=[0.0, 10000.0],
    )
    model.train_model(
        train_data_loader=train_data_loader,
        num_epochs=40,
        learning_rate=1e-5,
        learning_rate_end=1e-5,
        batch_size_stochastic_parameters=256,
        # batch_size_stochastic_parameters=5,
        functional_rhs=SpalartAllmaras_RHS(
            Re_tau_round=5200, g_clamp_val=1e15
        ),
        stochastic_parameters_sampler=func_param_sampler,
        test_data_loader=test_data_loader,
        log_folder="train_log",
        log_freq=100,
        save_freq=10000,
        loss_weights=[0.0, 10000.0],
    )
