"""
PINN-style variant of the polynomial embedding demo.

Differences with demo/polynomial_moment:
  - float64 precision everywhere (model, sampler, data)
  - two-stage training: Adamax first, then a deterministic LBFGS
    refinement stage on a frozen subset of the data
"""

import os

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from funnelup.functions.polynomial import Poly_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from funnelup.model.functional_encoder import FunctionalParametersEncoder

DTYPE = torch.float64

# Two-stage training settings
NUM_EPOCHS = 20
LBFGS_STEP_FRACTION = 0.2  # LBFGS steps as a fraction of the Adamax steps
LBFGS_NUM_DATA = 2048  # data entries frozen in the LBFGS closure


def make_posterior(data_dim):
    if os.path.isfile("posterior.npy"):
        return np.load("posterior.npy")
    else:
        posterior = np.random.uniform(
            low=-1.0, high=1.0, size=(10000, data_dim)
        )
        np.save("posterior.npy", posterior)
        return posterior


def make_data_input_loader(batch_size=128):
    input_parameters = np.random.uniform(low=0, high=1, size=(10000, 1))
    X_train, X_test = train_test_split(input_parameters, shuffle=True)
    train_dataset = torch.utils.data.TensorDataset(torch.from_numpy(X_train))
    test_dataset = torch.utils.data.TensorDataset(torch.from_numpy(X_test))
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
    data_dim = 5
    posterior = make_posterior(data_dim)
    func_param_sampler = StochasticParametersSamplerArray(
        posterior, dtype=DTYPE
    )
    model = FunctionalParametersEncoder(
        data_dim=data_dim,
        latent_dim=1,
        hidden_units=[128, 64, 32],
        activation_name="tanh",
        dtype=DTYPE,
    )
    train_data_loader, test_data_loader = make_data_input_loader(batch_size=32)
    num_steps_adamax = NUM_EPOCHS * len(train_data_loader)
    num_steps_lbfgs = int(LBFGS_STEP_FRACTION * num_steps_adamax)
    model.train_model(
        train_data_loader=train_data_loader,
        num_epochs=NUM_EPOCHS,
        learning_rate=1e-4,
        batch_size_stochastic_parameters=1024,
        functional_rhs=Poly_RHS(),
        stochastic_parameters_sampler=func_param_sampler,
        test_data_loader=test_data_loader,
        log_folder="train_log",
        log_freq=100,
        save_freq=1000,
        loss_weights=[0.0, 0.0, 1.0, 1.0],
        num_steps_lbfgs=num_steps_lbfgs,
        lbfgs_num_data=LBFGS_NUM_DATA,
    )
