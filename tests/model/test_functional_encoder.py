import os
import tempfile

import numpy as np
import torch

from funnelup.functions.burgers import NonLinearBurgers_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from funnelup.model.functional_encoder import FunctionalParametersEncoder
from funnelup.model.loss import mse_loss
from funnelup.utils.torch_utils import load_model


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

    # A held-out test sampler changes the logged test loss only. The two
    # samplers hold the same number of samples, so they consume the torch
    # random generator identically and training is unchanged
    held_out_stochastic_parameters = rng.uniform(0.0, 4.0, size=(200, 2))
    logs = []
    for test_sampler in [
        None,
        StochasticParametersSamplerArray(held_out_stochastic_parameters),
    ]:
        torch.manual_seed(0)
        model = FunctionalParametersEncoder(
            data_dim=2,
            latent_dim=1,
            hidden_units=[8],
            activation_name="tanh",
            loss_fn=mse_loss,
        )
        with tempfile.TemporaryDirectory() as log_folder:
            model.train_model(
                train_data_loader=train_data_loader,
                num_epochs=2,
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
                test_stochastic_parameters_sampler=test_sampler,
            )
            with open(os.path.join(log_folder, "train_loss.csv")) as f:
                train_log = f.read()
            with open(os.path.join(log_folder, "test_loss.csv")) as f:
                test_log = f.read()
        logs.append({"train": train_log, "test": test_log})
    log_same_test_train_xi, log_different_test_train_xi = logs
    assert (
        log_same_test_train_xi["train"] == log_different_test_train_xi["train"]
    )
    assert (
        log_same_test_train_xi["test"] != log_different_test_train_xi["test"]
    )

    # model_best.pt holds the model with the lowest logged test loss. A test
    # sampler with a single xi makes the test loss deterministic, and the
    # large learning rate makes the lowest test loss occur before the last
    # epoch
    single_xi_sampler = StochasticParametersSamplerArray(
        held_out_stochastic_parameters[:1]
    )
    torch.manual_seed(0)
    model = FunctionalParametersEncoder(
        data_dim=2,
        latent_dim=1,
        hidden_units=[8],
        activation_name="tanh",
        loss_fn=mse_loss,
    )
    with tempfile.TemporaryDirectory() as log_folder:
        model.train_model(
            train_data_loader=train_data_loader,
            num_epochs=3,
            learning_rate=1.0,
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
            test_stochastic_parameters_sampler=single_xi_sampler,
        )
        logged_test_loss = np.loadtxt(
            os.path.join(log_folder, "test_loss.csv"),
            delimiter=";",
            skiprows=1,
        )
        best_model = load_model(
            FunctionalParametersEncoder(
                data_dim=2,
                latent_dim=1,
                hidden_units=[8],
                activation_name="tanh",
                loss_fn=mse_loss,
            ),
            os.path.join(log_folder, "model_best.pt"),
        )
    best_test_loss = best_model.compute_test_loss(
        test_data_loader=test_data_loader,
        stochastic_parameters_sampler=single_xi_sampler,
        batch_size_stochastic_parameters=16,
        loss_fn=mse_loss,
        functional_rhs=NonLinearBurgers_RHS(),
        verbose=False,
        loss_weights=[0.0, 1.0],
        enable_mps=False,
        enable_cuda=False,
    )
    assert np.argmin(logged_test_loss[:, 1]) < logged_test_loss.shape[0] - 1
    assert np.isclose(best_test_loss[0], np.amin(logged_test_loss[:, 1]))

    # The test loss is logged after every epoch and every LBFGS step. The
    # given LBFGS stochastic parameters replace the sampled batch
    test_logs = {}
    final_parameters = {}
    for case in ["sampled_lbfgs_xi", "given_lbfgs_xi"]:
        if case == "given_lbfgs_xi":
            lbfgs_stochastic_parameters = torch.from_numpy(
                held_out_stochastic_parameters[:7]
            )
        else:
            lbfgs_stochastic_parameters = None
        torch.manual_seed(0)
        model = FunctionalParametersEncoder(
            data_dim=2,
            latent_dim=1,
            hidden_units=[8],
            activation_name="tanh",
            loss_fn=mse_loss,
        )
        with tempfile.TemporaryDirectory() as log_folder:
            model.train_model(
                train_data_loader=train_data_loader,
                num_epochs=2,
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
                num_steps_lbfgs=2,
                lbfgs_stochastic_parameters=lbfgs_stochastic_parameters,
                test_stochastic_parameters=torch.from_numpy(
                    held_out_stochastic_parameters[:20]
                ),
            )
            test_logs[case] = np.loadtxt(
                os.path.join(log_folder, "test_loss.csv"),
                delimiter=";",
                skiprows=1,
            )
        final_parameters[case] = torch.cat(
            [parameter.detach().flatten() for parameter in model.parameters()]
        )
    # 2 epochs of 6 steps, then 2 LBFGS steps
    assert list(test_logs["sampled_lbfgs_xi"][:, 0]) == [6.0, 12.0, 13.0, 14.0]
    assert not torch.equal(
        final_parameters["sampled_lbfgs_xi"],
        final_parameters["given_lbfgs_xi"],
    )

    # test_stochastic_parameters: every logged test loss uses all of them.
    # Without LBFGS, the last logged test loss is that of the final model
    test_stochastic_parameters = torch.from_numpy(
        held_out_stochastic_parameters[:20]
    )
    torch.manual_seed(0)
    model = FunctionalParametersEncoder(
        data_dim=2,
        latent_dim=1,
        hidden_units=[8],
        activation_name="tanh",
        loss_fn=mse_loss,
    )
    with tempfile.TemporaryDirectory() as log_folder:
        model.train_model(
            train_data_loader=train_data_loader,
            num_epochs=2,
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
            test_stochastic_parameters=test_stochastic_parameters,
        )
        logged_test_loss = np.loadtxt(
            os.path.join(log_folder, "test_loss.csv"),
            delimiter=";",
            skiprows=1,
        )
    final_test_loss = model.compute_test_loss(
        test_data_loader=test_data_loader,
        loss_fn=mse_loss,
        functional_rhs=NonLinearBurgers_RHS(),
        verbose=False,
        loss_weights=[0.0, 1.0],
        enable_mps=False,
        enable_cuda=False,
        stochastic_parameters=test_stochastic_parameters,
    )
    assert np.isclose(logged_test_loss[-1, 1], final_test_loss[0], rtol=1e-6)
    # test log: step, 5 mse terms, then L_inf (>= L, the unweighted mse_out)
    assert logged_test_loss.shape[1] == 7
    assert np.all(logged_test_loss[:, 6] >= logged_test_loss[:, 5])

    # num_steps: exactly num_steps Adamax steps, also when num_steps is a
    # multiple of the number of batches per epoch (6 here)
    for num_steps, expected_epoch_end_steps in [(9, [6, 9]), (12, [6, 12])]:
        torch.manual_seed(0)
        model = FunctionalParametersEncoder(
            data_dim=2,
            latent_dim=1,
            hidden_units=[8],
            activation_name="tanh",
            loss_fn=mse_loss,
        )
        with tempfile.TemporaryDirectory() as log_folder:
            model.train_model(
                train_data_loader=train_data_loader,
                num_epochs=1,
                num_steps=num_steps,
                learning_rate=1e-3,
                batch_size_stochastic_parameters=16,
                functional_rhs=NonLinearBurgers_RHS(),
                stochastic_parameters_sampler=StochasticParametersSamplerArray(
                    stochastic_parameters
                ),
                log_folder=log_folder,
                log_freq=1,
                save_freq=10**9,
                enable_mps=False,
                enable_cuda=False,
                loss_weights=[0.0, 1.0],
                test_data_loader=test_data_loader,
            )
            train_log = np.loadtxt(
                os.path.join(log_folder, "train_loss.csv"),
                delimiter=";",
                skiprows=1,
            )
            test_log = np.loadtxt(
                os.path.join(log_folder, "test_loss.csv"),
                delimiter=";",
                skiprows=1,
            )
        assert train_log[-1, 0] == num_steps
        assert list(test_log[:, 0]) == expected_epoch_end_steps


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

    # Fixed stochastic parameters: every test batch uses all of them, so the
    # loss does not depend on the random state, unlike with a sampler, and it
    # is the mean squared chi error over all features x all of them
    fixed_stochastic_parameters = torch.from_numpy(stochastic_parameters[:20])
    test_losses = {}
    for seed in [1, 2]:
        torch.manual_seed(seed)
        fixed_test_loss = model.compute_test_loss(
            test_data_loader=test_data_loader,
            loss_fn=mse_loss,
            functional_rhs=NonLinearBurgers_RHS(),
            verbose=False,
            loss_weights=[0.0, 1.0],
            enable_mps=False,
            enable_cuda=False,
            stochastic_parameters=fixed_stochastic_parameters,
        )
        torch.manual_seed(seed)
        sampled_test_loss = model.compute_test_loss(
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
        test_losses[seed] = {
            "fixed": fixed_test_loss[0],
            "sampled": sampled_test_loss[0],
        }
    assert test_losses[1]["fixed"] == test_losses[2]["fixed"]
    # with a sampler, one batch of xi is drawn per call and L_inf is returned
    assert len(sampled_test_loss) == 6
    assert sampled_test_loss[-1] > sampled_test_loss[4]
    assert test_losses[1]["sampled"] != test_losses[2]["sampled"]
    with torch.no_grad():
        xi = fixed_stochastic_parameters.float()
        chi_full = NonLinearBurgers_RHS()(xi, feature_parameters)
        chi_embedded = NonLinearBurgers_RHS()(model(xi), feature_parameters)
    expected_test_loss = torch.mean((chi_full - chi_embedded) ** 2).item()
    assert np.isclose(test_losses[1]["fixed"], expected_test_loss, rtol=1e-5)
    # L_inf, last of the returned losses: mean over xi of the max over the
    # features of the squared error
    assert len(fixed_test_loss) == 6
    squared_error = (chi_full - chi_embedded) ** 2
    expected_linf = torch.mean(torch.amax(squared_error, dim=1)).item()
    assert np.isclose(fixed_test_loss[-1], expected_linf, rtol=1e-5)
    assert fixed_test_loss[-1] > expected_test_loss


def test_standardization_is_explicit_affine_map():
    """With the moments of p_xi, the model is: standardize, plain encoder and
    decoder layers, destandardize (unbounded decoder)."""
    mean = torch.tensor([1.0, -2.0, 50.0])
    std = torch.tensor([0.1, 3.0, 20.0])
    torch.manual_seed(0)
    standardized_model = FunctionalParametersEncoder(
        data_dim=3,
        latent_dim=1,
        hidden_units=[8],
        loss_fn=mse_loss,
        stochastic_mean=mean,
        stochastic_std=std,
    )
    torch.manual_seed(0)
    plain_model = FunctionalParametersEncoder(
        data_dim=3, latent_dim=1, hidden_units=[8], loss_fn=mse_loss
    )
    xi = mean + std * torch.randn(7, 3)
    with torch.no_grad():
        expected = mean + std * plain_model((xi - mean) / std)
        assert torch.allclose(standardized_model(xi), expected, atol=1e-5)


def test_bounded_decoder_output_not_destandardized():
    """A bounded decoder outputs xi'' in [min_bounds, max_bounds], whatever
    the standardization of the encoder input."""
    torch.manual_seed(0)
    model = FunctionalParametersEncoder(
        data_dim=2,
        latent_dim=1,
        hidden_units=[8],
        loss_fn=mse_loss,
        final_activation_name="bounded",
        min_bounds=torch.tensor([0.0, 0.0]),
        max_bounds=torch.tensor([0.25, 0.25]),
        stochastic_mean=torch.tensor([100.0, 100.0]),
        stochastic_std=torch.tensor([50.0, 50.0]),
    )
    with torch.no_grad():
        reconstructed = model(torch.randn(50, 2) * 100)
    assert torch.all(reconstructed >= 0.0) and torch.all(reconstructed <= 0.25)


def test_no_standardization_keeps_state_dict_keys():
    """Without the moments of p_xi, the state dict has no standardization
    buffer, so checkpoints saved before standardization still load."""
    model = FunctionalParametersEncoder(
        data_dim=2, latent_dim=1, hidden_units=[8], loss_fn=mse_loss
    )
    for key in model.state_dict():
        assert "standardizer" not in key
        assert not key.startswith("decoder.bounder")
