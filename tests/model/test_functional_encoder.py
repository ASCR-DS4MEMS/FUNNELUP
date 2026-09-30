import os
import tempfile

import numpy as np
import torch

from gonue.functions.burgers import NonLinearBurgers_RHS
from gonue.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from gonue.model.functional_encoder import FunctionalParametersEncoder
from gonue.model.loss import mse_loss


def test_train_model():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    stochastic_parameters = rng.uniform(0.0, 4.0, size=(200, 2))
    feature_parameters = rng.uniform(-50.0, 50.0, size=(128, 1))
    feature_parameters = torch.from_numpy(feature_parameters).float()
    train_data_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(feature_parameters[:96]),
        batch_size=16,
        shuffle=True,
        drop_last=True,
    )
    test_data_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(feature_parameters[96:]),
        batch_size=16,
        shuffle=False,
        drop_last=True,
    )
    model = FunctionalParametersEncoder(
        data_dim=2,
        latent_dim=1,
        hidden_units=[8],
        activation_name="tanh",
        loss_fn=mse_loss,
    )

    # With GPU backends disabled, the evaluation of the test loss during
    # training must not move the model off the CPU
    with tempfile.TemporaryDirectory() as log_folder:
        model.train_model(
            train_data_loader=train_data_loader,
            num_epochs=1,
            num_steps=5,
            learning_rate=1e-3,
            batch_size_stochastic_parameters=16,
            functional_rhs=NonLinearBurgers_RHS(),
            stochastic_parameters_sampler=StochasticParametersSamplerArray(
                stochastic_parameters
            ),
            test_data_loader=test_data_loader,
            log_folder=log_folder,
            log_freq=1,
            save_freq=10**9,
            enable_mps=False,
            enable_cuda=False,
            loss_weights=[0.0, 1.0],
        )
        with open(os.path.join(log_folder, "test_loss.csv")) as f:
            test_loss_lines = f.read().splitlines()

    for parameter in model.parameters():
        assert parameter.device.type == "cpu"
    # header + at least one logged test loss
    assert len(test_loss_lines) >= 2


def test_compute_test_loss():
    rng = np.random.default_rng(0)
    stochastic_parameters = rng.uniform(0.0, 4.0, size=(200, 2))
    feature_parameters = rng.uniform(-50.0, 50.0, size=(64, 1))
    feature_parameters = torch.from_numpy(feature_parameters).float()
    test_data_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(feature_parameters),
        batch_size=16,
        shuffle=False,
        drop_last=True,
    )
    torch.manual_seed(0)
    model = FunctionalParametersEncoder(
        data_dim=2,
        latent_dim=1,
        hidden_units=[8],
        activation_name="tanh",
        loss_fn=mse_loss,
    )
    sampler = StochasticParametersSamplerArray(stochastic_parameters)

    test_losses = []
    for _ in range(2):
        torch.manual_seed(1)
        test_loss = model.compute_test_loss(
            test_data_loader=test_data_loader,
            stochastic_parameters_sampler=sampler,
            batch_size_stochastic_parameters=16,
            loss_fn=mse_loss,
            functional_rhs=NonLinearBurgers_RHS(),
            verbose=False,
            loss_weights=[0.0, 1.0],
            enable_mps=False,
            enable_cuda=False,
        )
        test_losses.append(test_loss)

    # With GPU backends disabled, the model stays on the CPU
    for parameter in model.parameters():
        assert parameter.device.type == "cpu"
    assert np.all(np.isfinite(test_losses[0]))
    # Same seed on the CPU gives the same loss
    assert test_losses[0] == test_losses[1]
