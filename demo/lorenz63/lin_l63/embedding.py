import os
from pathlib import Path

import numpy as np
import torch
from prettyPlot.plotting import *
from prettyPlot.progressBar import *
from sklearn.model_selection import train_test_split

from funnelup.functions.lorenz63 import LinearLorenz63_RHS, NonLinearLorenz63_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from funnelup.model.functional_encoder import (
    FunctionalParametersEncoder,
    mse_loss,
)
from funnelup.simulators.lorenz63 import Linear_L63_Simulator
from funnelup.utils.torch_utils import load_model


def make_posterior(n=10000):
    w1 = np.random.uniform(low=0, high=0.25, size=n)
    w2 = np.random.uniform(low=0, high=0.25, size=n)
    posterior = np.hstack((w1.reshape(-1, 1), w2.reshape(-1, 1)))
    return posterior


def make_input_parameters():
    file = Path("input_parameters.npy")
    if file.exists():
        tmp = np.load("input_parameters.npy")
        assert tmp.shape[1] == 1
        return tmp[:20000, :]
    else:
        sim = Linear_L63_Simulator()
        posterior = make_posterior()
        input_parameters = None

        n_sim = 200
        print_progress_bar(
            0,
            n_sim,
            prefix=f"Sim 0 / {n_sim} ",
            suffix="Complete",
            length=50,
        )
        for i in range(n_sim):
            w1 = posterior[i, 0]
            w2 = posterior[i, 1]
            y = sim.simulate(w1=w1, w2=w2)[:, 1].reshape(-1, 1)
            if input_parameters is None:
                input_parameters = y
            else:
                input_parameters = np.vstack((input_parameters, y))
            print_progress_bar(
                i + 1,
                n_sim,
                prefix=f"Sim {i+1} / {n_sim} ",
                suffix="Complete",
                length=50,
            )
        np.save(
            "input_parameters.npy",
            input_parameters[:20000, :],
            "input_parameters.npy",
        )
        return input_parameters[:20000, :]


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
        min_bounds=torch.Tensor(np.array([0.0, 0.0])),
        max_bounds=torch.Tensor(np.array([0.25, 0.25])),
    )
    train_data_loader, test_data_loader = make_data_input_loader(
        batch_size=256
    )
    # model = load_model(model, os.path.join("train_log_save", "model_20000.pt"))
    model.train_model(
        train_data_loader=train_data_loader,
        num_epochs=1000,
        learning_rate=1e-5,
        batch_size_stochastic_parameters=256,
        functional_rhs=LinearLorenz63_RHS(),
        stochastic_parameters_sampler=func_param_sampler,
        test_data_loader=test_data_loader,
        log_folder="train_log",
        log_freq=100,
        save_freq=1000,
        loss_weights=[0.0, 100.0],
    )
