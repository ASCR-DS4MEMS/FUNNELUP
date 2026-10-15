import os

import numpy as np
import torch
from prettyPlot.plotting import *
from sklearn.model_selection import train_test_split

from funnelup.functions.rational_polynomial import RationalPoly_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from funnelup.model.functional_encoder import (
    FunctionalParametersEncoder,
    wass_loss,
)


def make_posterior(data_dim=2):
    if os.path.isfile("posterior.npy"):
        return np.load("posterior.npy")
    else:
        posterior = np.random.uniform(
            low=0.3, high=10.0, size=(10000, data_dim)
        )
        np.save("posterior.npy", posterior)
        return posterior


def make_data_input_loader(batch_size=128):
    input_parameters = np.random.uniform(low=0.3, high=1, size=(10000, 1))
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
    x = np.linspace(0.3, 1, 100)
    post_params = make_posterior(data_dim=2)
    fig = plt.figure()
    for i in range(min(post_params.shape[0], 1000)):
        y = (post_params[i, 0] * x**6 + 1) / (
            post_params[i, 0] * x**6 + post_params[i, 1] * x**6
        )
        plt.plot(x, y, color="b", alpha=0.2)
    pretty_labels("x", "value", fontname="Times", fontsize=16, grid=False)
    os.makedirs("Figures", exist_ok=True)
    plt.savefig("Figures/random_samples.png")
    plt.savefig("Figures/random_samples.pdf")


if __name__ == "__main__":
    data_dim = 2
    posterior = make_posterior(data_dim)
    plot_functions()
    func_param_sampler = StochasticParametersSamplerArray(posterior)
    model = FunctionalParametersEncoder(
        data_dim=data_dim,
        latent_dim=1,
        hidden_units=[128, 64, 32],
        activation_name="tanh",
        loss_fn=wass_loss,
        final_activation_name="softplus",
    )
    train_data_loader, test_data_loader = make_data_input_loader(batch_size=32)
    model.train_model(
        train_data_loader=train_data_loader,
        num_epochs=100,
        learning_rate=1e-5,
        batch_size_stochastic_parameters=1024,
        functional_rhs=RationalPoly_RHS(),
        stochastic_parameters_sampler=func_param_sampler,
        test_data_loader=test_data_loader,
        log_folder="train_log",
        log_freq=100,
        save_freq=1000,
        loss_weights=[0.0, 0.0, 1.0, 0.0],
    )
