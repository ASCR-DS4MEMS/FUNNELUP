"""
PINN-style variant of the sa_mse embedding demo.

Differences with demo/sa_mse:
  - float64 precision everywhere (model, sampler, data)
  - two-stage training: the g_clamp continuation schedule is trained with
    Adamax as before, and the last continuation step is refined with a
    deterministic LBFGS stage on a frozen subset of the data

Expected data (same as demo/sa_mse):
  model_mcmc9/samples.npz  -- MCMC posterior samples
  input_pars/              -- sols.pkl and derivatives.pkl
"""

import os

import numpy as np
import torch
from data_utils import assemble_data
from sklearn.model_selection import train_test_split

from funnelup.functions.sa import SpalartAllmaras_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from funnelup.model.functional_encoder import (
    FunctionalParametersEncoder,
    mse_loss,
)

DTYPE = torch.float64

# Two-stage training settings
NUM_EPOCHS = 40  # Adamax epochs per continuation stage
LBFGS_STEP_FRACTION = 0.2  # LBFGS steps as a fraction of the Adamax steps
LBFGS_NUM_DATA = 4096  # data entries frozen in the LBFGS closure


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
    input_parameters = make_input_parameters().astype(np.float64)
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
    posterior = make_posterior()
    func_param_sampler = StochasticParametersSamplerArray(
        posterior, dtype=DTYPE
    )
    model = FunctionalParametersEncoder(
        data_dim=posterior.shape[1],
        latent_dim=1,
        hidden_units=[128, 64, 32],
        activation_name="tanh",
        loss_fn=mse_loss,
        final_activation_name="bounded",
        min_bounds=torch.Tensor(np.array([0.6, 0.125, -1.0, 0.001, 1.75])),
        max_bounds=torch.Tensor(np.array([1.0, 0.14, 1.0, 0.4, 2.5])),
        dtype=DTYPE,
    )
    train_data_loader, test_data_loader = make_data_input_loader(
        batch_size=256
    )
    num_steps_adamax = NUM_EPOCHS * len(train_data_loader)
    num_steps_lbfgs_last = int(LBFGS_STEP_FRACTION * num_steps_adamax)
    # g_clamp continuation schedule: (g_clamp_val, num_steps_lbfgs)
    # Only the last continuation step is refined with LBFGS
    continuation = [
        (None, 0),
        (1e8, 0),
        (1e12, 0),
        (1e15, num_steps_lbfgs_last),
    ]
    for istage, (g_clamp_val, num_steps_lbfgs) in enumerate(continuation):
        if g_clamp_val is None:
            functional_rhs = SpalartAllmaras_RHS(Re_tau_round=5200)
        else:
            functional_rhs = SpalartAllmaras_RHS(
                Re_tau_round=5200, g_clamp_val=g_clamp_val
            )
        model.train_model(
            train_data_loader=train_data_loader,
            num_epochs=NUM_EPOCHS,
            learning_rate=1e-3 if istage == 0 else 1e-5,
            learning_rate_end=1e-5,
            batch_size_stochastic_parameters=256,
            functional_rhs=functional_rhs,
            stochastic_parameters_sampler=func_param_sampler,
            test_data_loader=test_data_loader,
            log_folder="train_log",
            log_freq=100,
            save_freq=10000,
            loss_weights=[0.0, 10000.0],
            num_steps_lbfgs=num_steps_lbfgs,
            lbfgs_num_data=LBFGS_NUM_DATA,
        )
