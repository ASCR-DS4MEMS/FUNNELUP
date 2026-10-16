import copy
import math
import os
import pickle

import numpy as np
import optuna
import torch
import torch.distributions as dist
import torch.nn as nn
import torch.nn.functional as F
from prettyPlot.progressBar import print_progress_bar

from funnelup import logger
from funnelup.functions.polynomial import Poly_RHS
from funnelup.functions.sa import SpalartAllmaras_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
    StochasticParametersSamplerDistribution,
)
from funnelup.model.blocks import *
from funnelup.model.loss import *
from funnelup.utils.torch_utils import (
    find_best_checkpoint,
    get_device_type,
    get_num_parameters,
    load_model,
    log_training,
    prepare_log,
    save_model,
    to_logable,
)


def learning_rate_schedule(epoch, epoch_end, lr_beg, lr_end):
    epoch_end = max(epoch_end, 1)
    epoch_delay = epoch_end // 10
    if epoch < epoch_delay:
        return lr_beg
    else:
        return lr_beg * (lr_end / lr_beg) ** (
            min((epoch - epoch_delay) / epoch_end, 1.0)
        )


def _collect_lbfgs_feature_parameters(
    train_data_loader: torch.utils.data.DataLoader,
    lbfgs_num_data: int | None,
) -> torch.Tensor:
    """Training features frozen for the LBFGS stage: every dataset entry if
    lbfgs_num_data is None or not smaller than the dataset, otherwise the
    first lbfgs_num_data entries of a pass over train_data_loader."""
    n_entries = len(train_data_loader.dataset)
    if lbfgs_num_data is None or lbfgs_num_data >= n_entries:
        # Read the dataset directly: a training loader with drop_last=True
        # skips the entries of its last incomplete batch
        full_data_loader = torch.utils.data.DataLoader(
            train_data_loader.dataset,
            batch_size=train_data_loader.batch_size,
            shuffle=False,
            drop_last=False,
        )
        input_batches = []
        for batch in full_data_loader:
            input_batches.append(batch[0])
        feature_parameters = torch.cat(input_batches, dim=0)
    else:
        input_batches = []
        num_collected = 0
        for batch in train_data_loader:
            input_batches.append(batch[0])
            num_collected += batch[0].shape[0]
            if num_collected >= lbfgs_num_data:
                break
        feature_parameters = torch.cat(input_batches, dim=0)
        feature_parameters = feature_parameters[:lbfgs_num_data]
    return feature_parameters


class StochasticParameterStandardizer(nn.Module):
    """(x - mean) / std, with mean and std stored as buffers (saved in the
    state dict, so a checkpoint carries them)."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super(StochasticParameterStandardizer, self).__init__()
        assert torch.all(std > 0), "std must be positive"
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class StochasticParameterDestandardizer(nn.Module):
    """mean + std * x, the inverse of StochasticParameterStandardizer
    (buffers in the state dict)."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super(StochasticParameterDestandardizer, self).__init__()
        assert torch.all(std > 0), "std must be positive"
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mean + self.std * x


class Encoder(nn.Module):
    def __init__(
        self,
        data_dim: int,
        latent_dim: int,
        hidden_units: list[int],
        activation_name: str = "tanh",
        stochastic_mean: torch.Tensor | None = None,
        stochastic_std: torch.Tensor | None = None,
    ):
        logger.info("Creating Encoder")
        super(Encoder, self).__init__()
        # Standardized input when the moments of p_xi are given
        if stochastic_mean is not None:
            self.standardizer = StochasticParameterStandardizer(
                stochastic_mean, stochastic_std
            )
        else:
            self.standardizer = nn.Identity()

        layers = []
        last_unit = data_dim
        for iunit, unit in enumerate(hidden_units):
            layers.append(DenseBlock(last_unit, unit, activation_name))
            last_unit = unit
        layers.append(
            DenseBlock(last_unit, latent_dim, activation_name="identity")
        )

        self.layers = nn.Sequential(*layers)

        logger.info(f"\t{get_num_parameters(self)} parameters")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layers(self.standardizer(x))
        return x


class Bounder(nn.Module):
    def __init__(
        self,
        data_dim: int,
        min_bounds: torch.Tensor,
        max_bounds: torch.Tensor,
    ):
        logger.info("Creating Bounder")
        super(Bounder, self).__init__()
        self.min_bounds = min_bounds
        self.max_bounds = max_bounds
        assert self.min_bounds.shape == (data_dim,)
        assert self.max_bounds.shape == (data_dim,)
        logger.info(f"\tBounding {data_dim} parameters")
        for i in range(data_dim):
            logger.info(
                f"\t\t{i}: [{self.min_bounds[i]}, {self.max_bounds[i]}]"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.min_bounds = self.min_bounds.to(x.device)
        self.max_bounds = self.max_bounds.to(x.device)
        x_bounded = self.min_bounds + x * (self.max_bounds - self.min_bounds)
        return x_bounded


class Decoder(nn.Module):
    def __init__(
        self,
        data_dim: int,
        latent_dim: int,
        hidden_units: list[int],
        activation_name: str = "tanh",
        final_activation_name: str = "identity",
        min_bounds: torch.Tensor | None = None,
        max_bounds: torch.Tensor | None = None,
        stochastic_mean: torch.Tensor | None = None,
        stochastic_std: torch.Tensor | None = None,
    ):
        logger.info("Creating Decoder")
        super(Decoder, self).__init__()

        layers = []
        last_unit = latent_dim
        for iunit, unit in enumerate(hidden_units):
            layers.append(DenseBlock(last_unit, unit, activation_name))
            last_unit = unit
        if final_activation_name.lower() != "bounded":
            layers.append(
                DenseBlock(
                    last_unit, data_dim, activation_name=final_activation_name
                )
            )
            # An unbounded output is the standardized xi'' when the moments
            # of p_xi are given
            if stochastic_mean is not None:
                self.bounder = StochasticParameterDestandardizer(
                    stochastic_mean, stochastic_std
                )
            else:
                self.bounder = nn.Identity()
        else:
            # A bounded output is xi'' itself, in [min_bounds, max_bounds]
            assert min_bounds is not None
            assert max_bounds is not None
            layers.append(
                DenseBlock(last_unit, data_dim, activation_name="sigmoid")
            )
            self.bounder = Bounder(
                data_dim=data_dim, min_bounds=min_bounds, max_bounds=max_bounds
            )

        self.layers = nn.Sequential(*layers)

        logger.info(f"\t{get_num_parameters(self)} parameters")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layers(x)
        x = self.bounder(x)
        return x


class FunctionalParametersEncoder(nn.Module):
    def __init__(
        self,
        data_dim: int,
        latent_dim: int,
        hidden_units: list[int],
        activation_name: str = "tanh",
        final_activation_name: str = "identity",
        loss_fn=moment_match_loss,
        min_bounds: torch.Tensor | None = None,
        max_bounds: torch.Tensor | None = None,
        dtype: torch.dtype = torch.float32,
        stochastic_mean: torch.Tensor | None = None,
        stochastic_std: torch.Tensor | None = None,
    ):
        """Encoder g and decoder g_dagger of the stochastic parameters xi.

        stochastic_mean and stochastic_std (mean and standard deviation of
        p_xi, shape (data_dim,)), when given, standardize the encoder input
        and, for an unbounded decoder, destandardize its output. They are
        buffers of the model, so its checkpoints carry them; None (default):
        no standardization.
        """
        super(FunctionalParametersEncoder, self).__init__()
        self.data_dim = data_dim
        self.latent_dim = latent_dim
        self.hidden_units = hidden_units
        self.activation_name = activation_name
        self.final_activation_name = final_activation_name
        self.dtype = dtype
        if min_bounds is not None:
            min_bounds = min_bounds.to(dtype)
        if max_bounds is not None:
            max_bounds = max_bounds.to(dtype)
        self.min_bounds = min_bounds
        self.max_bounds = max_bounds
        assert (stochastic_mean is None) == (
            stochastic_std is None
        ), "give both stochastic_mean and stochastic_std or neither"
        if stochastic_mean is not None:
            stochastic_mean = stochastic_mean.to(dtype)
            stochastic_std = stochastic_std.to(dtype)
            assert stochastic_mean.shape == (data_dim,)
            assert stochastic_std.shape == (data_dim,)
        self.stochastic_mean = stochastic_mean
        self.stochastic_std = stochastic_std
        logger.info(
            f"Creating functional parameters encoder ({self.data_dim} dim -> {self.latent_dim} dim)"
        )
        self.encoder = Encoder(
            data_dim=self.data_dim,
            latent_dim=self.latent_dim,
            hidden_units=self.hidden_units,
            activation_name=self.activation_name,
            stochastic_mean=self.stochastic_mean,
            stochastic_std=self.stochastic_std,
        )
        self.decoder = Decoder(
            data_dim=self.data_dim,
            latent_dim=self.latent_dim,
            hidden_units=list(reversed(self.hidden_units)),
            activation_name=self.activation_name,
            final_activation_name=self.final_activation_name,
            min_bounds=self.min_bounds,
            max_bounds=self.max_bounds,
            stochastic_mean=self.stochastic_mean,
            stochastic_std=self.stochastic_std,
        )

        self.to(self.dtype)

        self.loss_fn = loss_fn
        assert self.loss_fn in [moment_match_loss, wass_loss, mse_loss]
        self.make_attributes_dict()

    def make_attributes_dict(self):
        self.attributes_dict = {
            "data_dim": self.data_dim,
            "latent_dim": self.latent_dim,
            "hidden_units": self.hidden_units,
            "activation_name": self.activation_name,
            "final_activation_name": self.final_activation_name,
            "min_bounds": self.min_bounds,
            "max_bounds": self.max_bounds,
            "dtype": self.dtype,
            "stochastic_mean": self.stochastic_mean,
            "stochastic_std": self.stochastic_std,
        }

    @classmethod
    def from_log_folder(
        cls,
        log_folder: str,
        loss_fn=moment_match_loss,
        checkpoint_file: str | None = None,
    ) -> "FunctionalParametersEncoder":
        """Rebuild a trained encoder from a training log folder.

        Reads the architecture from ``model_attributes.pkl`` and loads
        ``checkpoint_file`` (default: the checkpoint with the lowest test
        loss, see ``find_best_checkpoint``). Returns the model in eval mode.
        """
        with open(os.path.join(log_folder, "model_attributes.pkl"), "rb") as f:
            attributes = pickle.load(f)
        model = cls(loss_fn=loss_fn, **attributes)
        if checkpoint_file is None:
            checkpoint_file = find_best_checkpoint(log_folder)
        model = load_model(model, checkpoint_file)
        model.eval()
        return model

    def forward(self, stochastic_parameters: torch.Tensor) -> torch.Tensor:
        device = next(self.encoder.parameters()).device
        stochastic_parameters_encoded = self.encoder(
            stochastic_parameters.to(device=device, dtype=self.dtype)
        )
        stochastic_parameters_decoded = self.decoder(
            stochastic_parameters_encoded
        )
        return stochastic_parameters_decoded

    def step_fn(
        self,
        batch_feature_parameters,
        stochastic_parameters_sampler,
        batch_size_stochastic_parameters,
        loss_fn,
        functional_rhs: Poly_RHS | SpalartAllmaras_RHS | None = None,
        loss_weights=list[float],
    ):

        device = next(self.parameters()).device
        batch_stochastic_parameters = stochastic_parameters_sampler.sample(
            batch_size_stochastic_parameters
        )
        batch_stochastic_parameters = batch_stochastic_parameters.to(
            device=device, dtype=self.dtype
        )
        predicted_stochastic_parameters = self(batch_stochastic_parameters)
        loss_info = loss_fn(
            batch_feature_parameters.to(device=device, dtype=self.dtype),
            batch_stochastic_parameters,
            predicted_stochastic_parameters,
            functional_rhs,
            loss_weights,
        )
        return loss_info

    def train_model(
        self,
        train_data_loader: torch.utils.data.DataLoader,
        num_epochs: int,
        learning_rate: float,
        learning_rate_end: float | None = None,
        batch_size_stochastic_parameters: int = 128,
        functional_rhs: Poly_RHS | SpalartAllmaras_RHS | None = None,
        stochastic_parameters_sampler: (
            StochasticParametersSamplerArray
            | StochasticParametersSamplerDistribution
            | None
        ) = None,
        test_data_loader: torch.utils.data.DataLoader | None = None,
        num_steps: int | None = None,
        num_steps_test: int | None = None,
        log_folder: str = "train_log",
        log_freq: int = 100,
        save_freq: int = 1000,
        enable_mps: bool = True,
        enable_cuda: bool = True,
        trial=None,
        loss_weights: list[float] = [1.0, 1.0, 1.0, 1.0],
        num_steps_lbfgs: int = 0,
        lbfgs_num_data: int | None = None,
        lbfgs_learning_rate: float = 1.0,
        lbfgs_history_size: int = 50,
        lbfgs_max_iter: int = 20,
        kwargs={},
        test_stochastic_parameters_sampler: (
            StochasticParametersSamplerArray
            | StochasticParametersSamplerDistribution
            | None
        ) = None,
        lbfgs_stochastic_parameters: torch.Tensor | None = None,
        test_stochastic_parameters: torch.Tensor | None = None,
    ):
        # test_stochastic_parameters: fixed stochastic parameters of the test
        # loss, all used for every test batch (None: one batch drawn from the
        # test sampler at each test evaluation).
        # lbfgs_stochastic_parameters: stochastic parameters frozen for the
        # LBFGS stage (None: one batch drawn from the training sampler).
        # The test loss is logged after every epoch and every LBFGS step.

        assert (
            test_stochastic_parameters is None
            or test_stochastic_parameters_sampler is None
        ), "give test_stochastic_parameters or its sampler, not both"
        # Sampler of the test loss: held-out stochastic parameters if given,
        # otherwise the training sampler
        if test_stochastic_parameters_sampler is None:
            test_loss_sampler = stochastic_parameters_sampler
        else:
            test_loss_sampler = test_stochastic_parameters_sampler

        # Device set up
        if self.dtype == torch.float64 and enable_mps:
            logger.warning(
                "float64 is not supported on MPS, disabling MPS backend"
            )
            enable_mps = False
        device_type = get_device_type(
            enable_mps=enable_mps, enable_cuda=enable_cuda
        )
        device = torch.device(device_type)

        # Save the initial model and config
        save_model(
            step=0,
            model=self,
            log_folder=log_folder,
            save_model_attributes=True,
            attributes_dict=self.attributes_dict,
        )

        if learning_rate_end is None:
            logger.warning(
                f"Learning rate will decrease from {learning_rate:.2g} to {learning_rate/100.0:.2g}"
            )
            learning_rate_end = learning_rate / 100.0

        logger.info(f"Device = {device}")
        self.to(device)

        optimizer = torch.optim.Adamax(
            self.parameters(), lr=learning_rate, weight_decay=1e-5
        )
        num_batch = len(train_data_loader)
        self.train()
        # Lowest test loss so far; its model is saved as model_best.pt
        best_test_loss = np.inf

        prepare_log(log_folder, self.loss_fn)

        def log_test_loss(step: int, best_test_loss: float):
            """Compute and log the test loss at step; save model_best.pt if it
            is lower than best_test_loss. Returns the test loss and the lowest
            test loss so far."""
            test_loss = self.compute_test_loss(
                test_data_loader=test_data_loader,
                stochastic_parameters_sampler=test_loss_sampler,
                batch_size_stochastic_parameters=batch_size_stochastic_parameters,
                loss_fn=self.loss_fn,
                functional_rhs=functional_rhs,
                num_steps=num_steps_test,
                verbose=False,
                loss_weights=loss_weights,
                enable_mps=enable_mps,
                enable_cuda=enable_cuda,
                stochastic_parameters=test_stochastic_parameters,
            )
            log_training(
                step,
                list(test_loss),
                log_folder,
                filename="test_loss.csv",
            )
            if test_loss[0] < best_test_loss:
                best_test_loss = test_loss[0]
                save_model(
                    model=self,
                    log_folder=log_folder,
                    suffix_bypass="best",
                    save_model_attributes=False,
                )
            return test_loss, best_test_loss

        if num_steps is not None:
            total_steps = num_steps
            # Enough epochs for num_steps steps, the last one possibly
            # partial: no extra epoch when num_steps is a multiple of
            # num_batch
            num_epochs = math.ceil(num_steps / num_batch)
        else:
            total_steps = num_batch * num_epochs
        # train
        print_progress_bar(
            0,
            total_steps,
            prefix=f"Loss = ? Step 0 / {total_steps} ",
            suffix="Complete",
            length=50,
        )

        for epoch in range(num_epochs):
            # Set LR for this epoch
            for param_group in optimizer.param_groups:
                param_group["lr"] = learning_rate_schedule(
                    epoch,
                    num_epochs * 3 // 4,
                    learning_rate,
                    learning_rate_end,
                )

            for step, batch in enumerate(train_data_loader):
                current_step = epoch * num_batch + (step + 1)
                # Reinitialize grads
                optimizer.zero_grad()
                # Compute loss
                try:
                    loss_info = self.step_fn(
                        batch_feature_parameters=batch[0],
                        stochastic_parameters_sampler=stochastic_parameters_sampler,
                        batch_size_stochastic_parameters=batch_size_stochastic_parameters,
                        loss_fn=self.loss_fn,
                        functional_rhs=functional_rhs,
                        loss_weights=loss_weights,
                    )

                    if self.loss_fn == moment_match_loss:
                        loss = loss_info[0]
                        loss_recons_stochastic_parameters = loss_info[1]
                        loss_recons_out = loss_info[2]
                        loss_mean = loss_info[3]
                        loss_var = loss_info[4]
                        unweighted_loss_recons_stochastic_parameters = (
                            loss_info[5]
                        )
                        unweighted_loss_recons_out = loss_info[6]
                        unweighted_loss_mean = loss_info[7]
                        unweighted_loss_var = loss_info[8]

                    elif self.loss_fn == wass_loss:
                        loss = loss_info[0]
                        loss_recons_stochastic_parameters = loss_info[1]
                        loss_recons_out = loss_info[2]
                        loss_wass = loss_info[3]
                        unweighted_loss_recons_stochastic_parameters = (
                            loss_info[4]
                        )
                        unweighted_loss_recons_out = loss_info[5]
                        unweighted_loss_wass = loss_info[6]

                    elif self.loss_fn == mse_loss:
                        loss = loss_info[0]
                        loss_recons_stochastic_parameters = loss_info[1]
                        loss_recons_out = loss_info[2]
                        unweighted_loss_recons_stochastic_parameters = (
                            loss_info[3]
                        )
                        unweighted_loss_recons_out = loss_info[4]

                    # Do backprop and optimizer step
                    if ~(torch.isnan(loss) | torch.isinf(loss)):
                        loss.backward()

                        # print("Gradients before optimizer.step():")
                        # for name, param in self.named_parameters():
                        #    if param.grad is not None:
                        #        print(f"Layer: {name} | Gradient norm: {param.grad.norm().item()}")
                        #    else:
                        #        print(f"Layer: {name} | Gradient is None")

                        optimizer.step()
                except (torch.OutOfMemoryError, RuntimeError) as err:
                    if trial is not None:
                        # Make sure hyper par tuning can proceed
                        raise optuna.exceptions.TrialPruned()
                    else:
                        raise err

                logged = False
                if current_step % save_freq == 0:
                    logged = True
                    log_training(
                        current_step,
                        list(loss_info),
                        log_folder,
                        filename="train_loss.csv",
                    )
                    save_model(
                        step=current_step,
                        model=self,
                        log_folder=log_folder,
                        save_model_attributes=False,
                    )
                elif current_step % log_freq == 0 and not logged:
                    log_training(
                        current_step,
                        list(loss_info),
                        log_folder,
                        filename="train_loss.csv",
                    )
                    log_prefix = f"Loss = {to_logable(loss):.4g}"
                    log_prefix += f" SP = {to_logable(loss_recons_stochastic_parameters)/to_logable(loss):.2f}"
                    log_prefix += f" O = {to_logable(loss_recons_out)/to_logable(loss):.2f}"
                    if self.loss_fn == moment_match_loss:
                        log_prefix += f" M1 = {to_logable(loss_mean)/to_logable(loss):.2f}"
                        log_prefix += f" M2 = {to_logable(loss_var)/to_logable(loss):.2f}"
                    elif self.loss_fn == wass_loss:
                        log_prefix += f" W = {to_logable(loss_wass)/to_logable(loss):.2f}"
                    log_prefix += f" Step = {current_step} / {total_steps}"

                    print_progress_bar(
                        current_step,
                        total_steps,
                        prefix=log_prefix,
                        suffix="Complete",
                        length=50,
                    )

                if current_step >= total_steps:
                    break
                # if trial is not None:
                #    # Handle pruning based on the intermediate value.
                #    if (
                #        trial.should_prune()
                #        or np.isnan(loss.item())
                #        or np.isinf(loss.item())
                #    ):
                #        raise optuna.exceptions.TrialPruned()

            if test_data_loader is not None:
                test_loss, best_test_loss = log_test_loss(
                    current_step, best_test_loss
                )
                self.train()
            else:
                test_loss = None
            # if trial is not None:
            #    if test_loss is not None:
            #        # First element of the test loss tuple is the total loss
            #        trial.report(test_loss[0], epoch)
            #    # Handle pruning based on the intermediate value.
            #    if trial.should_prune():
            #        raise optuna.exceptions.TrialPruned()

        if num_steps_lbfgs > 0:
            if test_data_loader is not None:
                lbfgs_log_test_loss = log_test_loss
            else:
                lbfgs_log_test_loss = None
            try:
                best_test_loss = self._train_lbfgs_stage(
                    train_data_loader=train_data_loader,
                    stochastic_parameters_sampler=stochastic_parameters_sampler,
                    batch_size_stochastic_parameters=batch_size_stochastic_parameters,
                    functional_rhs=functional_rhs,
                    num_steps_lbfgs=num_steps_lbfgs,
                    lbfgs_num_data=lbfgs_num_data,
                    lbfgs_learning_rate=lbfgs_learning_rate,
                    lbfgs_history_size=lbfgs_history_size,
                    lbfgs_max_iter=lbfgs_max_iter,
                    loss_weights=loss_weights,
                    log_folder=log_folder,
                    step_offset=total_steps,
                    lbfgs_stochastic_parameters=lbfgs_stochastic_parameters,
                    log_test_loss=lbfgs_log_test_loss,
                    best_test_loss=best_test_loss,
                )
            except (torch.OutOfMemoryError, RuntimeError) as err:
                if trial is not None:
                    # Make sure hyper par tuning can proceed
                    raise optuna.exceptions.TrialPruned()
                else:
                    raise err

        save_model(
            step=total_steps,
            model=self,
            log_folder=log_folder,
            suffix_bypass="final",
            save_model_attributes=False,
        )

    def _train_lbfgs_stage(
        self,
        train_data_loader: torch.utils.data.DataLoader,
        stochastic_parameters_sampler,
        batch_size_stochastic_parameters: int,
        functional_rhs,
        num_steps_lbfgs: int,
        lbfgs_num_data: int | None,
        lbfgs_learning_rate: float,
        lbfgs_history_size: int,
        lbfgs_max_iter: int,
        loss_weights: list[float],
        log_folder: str,
        step_offset: int = 0,
        lbfgs_stochastic_parameters: torch.Tensor | None = None,
        log_test_loss=None,
        best_test_loss: float = np.inf,
    ) -> float:
        """Deterministic LBFGS refinement stage (PINN-style second stage).

        The input data and the functional parameter samples are frozen before
        the stage starts so that the loss is deterministic across closure
        evaluations (required for the LBFGS line search).

        Parameters
        ----------
        lbfgs_num_data:
            Number of dataset entries used in the closure.
            None means the full training set.
        step_offset:
            Step number at which the first stage stopped, used to continue
            the numbering in the training log.
        lbfgs_stochastic_parameters:
            Stochastic parameters used in the closure. None means one batch
            drawn from the sampler.
        log_test_loss:
            Called as log_test_loss(step, best_test_loss) after each step to
            log the test loss, if not None; returns the test loss and the
            lowest test loss so far.
        best_test_loss:
            Lowest test loss before the stage.

        Returns
        -------
        Lowest test loss at the end of the stage.
        """
        device = next(self.parameters()).device
        logger.info(
            f"Starting LBFGS stage ({num_steps_lbfgs} steps) on {device}"
        )

        # Freeze the input data used by the closure
        feature_parameters = _collect_lbfgs_feature_parameters(
            train_data_loader, lbfgs_num_data
        )
        feature_parameters = feature_parameters.to(
            device=device, dtype=self.dtype
        )
        logger.info(f"\tLBFGS uses {feature_parameters.shape[0]} data entries")

        # Freeze the stochastic parameters of the LBFGS stage
        if lbfgs_stochastic_parameters is None:
            lbfgs_stochastic_parameters = stochastic_parameters_sampler.sample(
                batch_size_stochastic_parameters
            )
        lbfgs_stochastic_parameters = lbfgs_stochastic_parameters.to(
            device=device, dtype=self.dtype
        )
        logger.info(
            f"\tLBFGS uses {lbfgs_stochastic_parameters.shape[0]} "
            "stochastic parameters"
        )

        # Checkpoint so a diverging LBFGS cannot lose the first-stage result
        save_model(
            step=step_offset,
            model=self,
            log_folder=log_folder,
            suffix_bypass="pre_lbfgs",
            save_model_attributes=False,
        )
        safe_state = copy.deepcopy(self.state_dict())

        optimizer = torch.optim.LBFGS(
            self.parameters(),
            lr=lbfgs_learning_rate,
            max_iter=lbfgs_max_iter,
            history_size=lbfgs_history_size,
            line_search_fn="strong_wolfe",
        )

        loss_info_holder = []

        def closure():
            optimizer.zero_grad()
            predicted_stochastic_parameters = self(lbfgs_stochastic_parameters)
            loss_info = self.loss_fn(
                feature_parameters,
                lbfgs_stochastic_parameters,
                predicted_stochastic_parameters,
                functional_rhs,
                loss_weights,
            )
            loss_info_holder.clear()
            loss_info_holder.extend(loss_info)
            loss = loss_info[0]
            loss.backward()
            return loss

        self.train()
        for step in range(1, num_steps_lbfgs + 1):
            optimizer.step(closure)
            loss = loss_info_holder[0]
            if torch.isnan(loss) | torch.isinf(loss):
                logger.warning(
                    "LBFGS diverged, restoring pre-LBFGS model and stopping"
                )
                self.load_state_dict(safe_state)
                break
            log_training(
                step_offset + step,
                list(loss_info_holder),
                log_folder,
                filename="train_loss.csv",
            )
            print_progress_bar(
                step,
                num_steps_lbfgs,
                prefix=f"LBFGS Loss = {to_logable(loss):.4g} Step = {step} / {num_steps_lbfgs}",
                suffix="Complete",
                length=50,
            )
            if log_test_loss is not None:
                _, best_test_loss = log_test_loss(
                    step_offset + step, best_test_loss
                )
                self.train()

        return best_test_loss

    def compute_test_loss(
        self,
        test_data_loader: torch.utils.data.DataLoader,
        num_steps: int | None = None,
        stochastic_parameters_sampler=None,
        batch_size_stochastic_parameters=None,
        loss_fn=None,
        functional_rhs=None,
        verbose=True,
        loss_weights=[1.0, 1.0, 1.0, 1.0],
        enable_mps: bool = True,
        enable_cuda: bool = True,
        stochastic_parameters: torch.Tensor | None = None,
    ):
        # Every test batch uses the same stochastic parameters:
        # stochastic_parameters if given (deterministic test loss), otherwise
        # one batch drawn from stochastic_parameters_sampler at this call.
        # L_inf is appended to the returned losses: the mean over the
        # stochastic parameters of the maximum over the test features of the
        # squared error of the functional output.

        # Device set up
        device_type = get_device_type(
            enable_mps=(enable_mps and self.dtype != torch.float64),
            enable_cuda=enable_cuda,
        )
        device = torch.device(device_type)
        if verbose:
            print("Device = ", device)

        self.to(device)
        num_batch_test = len(test_data_loader)
        self.eval()
        if num_steps is not None:
            total_steps = num_steps
        else:
            total_steps = num_batch_test

        loss_ave = 0
        loss_recons_stochastic_parameters_ave = 0
        loss_recons_out_ave = 0
        loss_mean_ave = 0
        loss_var_ave = 0
        loss_wass_ave = 0
        u_loss_recons_stochastic_parameters_ave = 0
        u_loss_recons_out_ave = 0
        u_loss_mean_ave = 0
        u_loss_var_ave = 0
        u_loss_wass_ave = 0
        num_el = 0
        if stochastic_parameters is None:
            stochastic_parameters = stochastic_parameters_sampler.sample(
                batch_size_stochastic_parameters
            )
        with torch.no_grad():
            fixed_stochastic_parameters = stochastic_parameters.to(
                device=device, dtype=self.dtype
            )
            fixed_predicted_stochastic_parameters = self(
                fixed_stochastic_parameters
            )
            # Running maximum over the test features, per stochastic parameter
            max_squared_error = None
            for step, batch in enumerate(test_data_loader):
                current_step = step + 1
                batch_feature_parameters = batch[0].to(
                    device=device, dtype=self.dtype
                )
                output_true = functional_rhs(
                    fixed_stochastic_parameters, batch_feature_parameters
                )
                output_predicted = functional_rhs(
                    fixed_predicted_stochastic_parameters,
                    batch_feature_parameters,
                )
                squared_error = (output_true - output_predicted) ** 2
                squared_error = squared_error.reshape(
                    squared_error.shape[0], -1
                )
                batch_max = torch.amax(squared_error, dim=1)
                if max_squared_error is None:
                    max_squared_error = batch_max
                else:
                    max_squared_error = torch.maximum(
                        max_squared_error, batch_max
                    )
                loss_info = loss_fn(
                    batch_feature_parameters,
                    fixed_stochastic_parameters,
                    fixed_predicted_stochastic_parameters,
                    functional_rhs,
                    loss_weights,
                )
                if self.loss_fn == moment_match_loss:
                    loss = loss_info[0]
                    loss_recons_stochastic_parameters = loss_info[1]
                    loss_recons_out = loss_info[2]
                    loss_mean = loss_info[3]
                    loss_var = loss_info[4]
                    unweighted_loss_recons_stochastic_parameters = loss_info[5]
                    unweighted_loss_recons_out = loss_info[6]
                    unweighted_loss_mean = loss_info[7]
                    unweighted_loss_var = loss_info[8]

                    loss_ave += to_logable(loss) * batch[0].shape[0]
                    loss_recons_stochastic_parameters_ave += (
                        to_logable(loss_recons_stochastic_parameters)
                        * batch[0].shape[0]
                    )
                    loss_recons_out_ave += (
                        to_logable(loss_recons_out) * batch[0].shape[0]
                    )
                    loss_mean_ave += to_logable(loss_mean) * batch[0].shape[0]
                    loss_var_ave += to_logable(loss_var) * batch[0].shape[0]
                    u_loss_recons_stochastic_parameters_ave += (
                        to_logable(
                            unweighted_loss_recons_stochastic_parameters
                        )
                        * batch[0].shape[0]
                    )
                    u_loss_recons_out_ave += (
                        to_logable(unweighted_loss_recons_out)
                        * batch[0].shape[0]
                    )
                    u_loss_mean_ave += (
                        to_logable(unweighted_loss_mean) * batch[0].shape[0]
                    )
                    u_loss_var_ave += (
                        to_logable(unweighted_loss_var) * batch[0].shape[0]
                    )

                elif self.loss_fn == wass_loss:
                    loss = loss_info[0]
                    loss_recons_stochastic_parameters = loss_info[1]
                    loss_recons_out = loss_info[2]
                    loss_wass = loss_info[3]
                    unweighted_loss_recons_stochastic_parameters = loss_info[4]
                    unweighted_loss_recons_out = loss_info[5]
                    unweighted_loss_wass = loss_info[6]

                    loss_ave += to_logable(loss) * batch[0].shape[0]
                    loss_recons_stochastic_parameters_ave += (
                        to_logable(loss_recons_stochastic_parameters)
                        * batch[0].shape[0]
                    )
                    loss_recons_out_ave += (
                        to_logable(loss_recons_out) * batch[0].shape[0]
                    )
                    loss_wass_ave += to_logable(loss_wass) * batch[0].shape[0]
                    u_loss_recons_stochastic_parameters_ave += (
                        to_logable(
                            unweighted_loss_recons_stochastic_parameters
                        )
                        * batch[0].shape[0]
                    )
                    u_loss_recons_out_ave += (
                        to_logable(unweighted_loss_recons_out)
                        * batch[0].shape[0]
                    )
                    u_loss_wass_ave += (
                        to_logable(unweighted_loss_wass) * batch[0].shape[0]
                    )
                elif self.loss_fn == mse_loss:
                    loss = loss_info[0]
                    loss_recons_stochastic_parameters = loss_info[1]
                    loss_recons_out = loss_info[2]
                    unweighted_loss_recons_stochastic_parameters = loss_info[3]
                    unweighted_loss_recons_out = loss_info[4]

                    loss_ave += to_logable(loss) * batch[0].shape[0]
                    loss_recons_stochastic_parameters_ave += (
                        to_logable(loss_recons_stochastic_parameters)
                        * batch[0].shape[0]
                    )
                    loss_recons_out_ave += (
                        to_logable(loss_recons_out) * batch[0].shape[0]
                    )
                    u_loss_recons_stochastic_parameters_ave += (
                        to_logable(
                            unweighted_loss_recons_stochastic_parameters
                        )
                        * batch[0].shape[0]
                    )
                    u_loss_recons_out_ave += (
                        to_logable(unweighted_loss_recons_out)
                        * batch[0].shape[0]
                    )

                num_el += batch[0].shape[0]
                if current_step >= total_steps:
                    break

        if self.loss_fn == moment_match_loss:
            loss_ave /= num_el
            loss_recons_stochastic_parameters_ave /= num_el
            loss_recons_out_ave /= num_el
            loss_mean_ave /= num_el
            loss_var_ave /= num_el
            u_loss_recons_stochastic_parameters_ave /= num_el
            u_loss_recons_out_ave /= num_el
            u_loss_mean_ave /= num_el
            u_loss_var_ave /= num_el
            test_losses = (
                loss_ave,
                loss_recons_stochastic_parameters_ave,
                loss_recons_out_ave,
                loss_mean_ave,
                loss_var_ave,
                u_loss_recons_stochastic_parameters_ave,
                u_loss_recons_out_ave,
                u_loss_mean_ave,
                u_loss_var_ave,
            )
        elif self.loss_fn == wass_loss:
            loss_ave /= num_el
            loss_recons_stochastic_parameters_ave /= num_el
            loss_recons_out_ave /= num_el
            loss_wass_ave /= num_el
            u_loss_recons_stochastic_parameters_ave /= num_el
            u_loss_recons_out_ave /= num_el
            u_loss_wass_ave /= num_el
            test_losses = (
                loss_ave,
                loss_recons_stochastic_parameters_ave,
                loss_recons_out_ave,
                loss_wass_ave,
                u_loss_recons_stochastic_parameters_ave,
                u_loss_recons_out_ave,
                u_loss_wass_ave,
            )
        elif self.loss_fn == mse_loss:
            loss_ave /= num_el
            loss_recons_stochastic_parameters_ave /= num_el
            loss_recons_out_ave /= num_el
            u_loss_recons_stochastic_parameters_ave /= num_el
            u_loss_recons_out_ave /= num_el
            test_losses = (
                loss_ave,
                loss_recons_stochastic_parameters_ave,
                loss_recons_out_ave,
                u_loss_recons_stochastic_parameters_ave,
                u_loss_recons_out_ave,
            )
        linf = to_logable(torch.mean(max_squared_error))
        test_losses = test_losses + (linf,)
        return test_losses
