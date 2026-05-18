import pickle

import numpy as np
import optuna
import torch
import torch.distributions as dist
import torch.nn as nn
import torch.nn.functional as F
from prettyPlot.progressBar import print_progress_bar

from gonue import logger
from gonue.functions.functional_parameters_sampler import (
    FunctionalParametersSamplerArray,
    FunctionalParametersSamplerDistribution,
)
from gonue.functions.polynomial import Poly_RHS
from gonue.functions.sa import SpalartAllmaras_RHS
from gonue.model.blocks import *
from gonue.model.loss import *
from gonue.utils.torch_utils import (
    get_device_type,
    get_num_parameters,
    load_model,
    log_training,
    prepare_log,
    save_model,
    to_logable,
)


def learning_rate_schedule(epoch, epoch_end, lr_beg, lr_end):
    epoch_delay = epoch_end // 10
    if epoch < epoch_delay:
        return lr_beg
    else:
        return lr_beg * (lr_end / lr_beg) ** (
            min((epoch - epoch_delay) / epoch_end, 1.0)
        )


class Encoder(nn.Module):
    def __init__(
        self,
        data_dim: int,
        latent_dim: int,
        hidden_units: list[int],
        activation_name: str = "tanh",
    ):
        logger.info("Creating Encoder")
        super(Encoder, self).__init__()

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
        x = self.layers(x)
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
            self.bounder = nn.Identity()
        else:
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
    ):
        super(FunctionalParametersEncoder, self).__init__()
        self.data_dim = data_dim
        self.latent_dim = latent_dim
        self.hidden_units = hidden_units
        self.activation_name = activation_name
        self.final_activation_name = final_activation_name
        self.min_bounds = min_bounds
        self.max_bounds = max_bounds
        logger.info(
            f"Creating functional parameters encoder ({self.data_dim} dim -> {self.latent_dim} dim)"
        )
        self.encoder = Encoder(
            data_dim=self.data_dim,
            latent_dim=self.latent_dim,
            hidden_units=self.hidden_units,
            activation_name=self.activation_name,
        )
        self.decoder = Decoder(
            data_dim=self.data_dim,
            latent_dim=self.latent_dim,
            hidden_units=list(reversed(self.hidden_units)),
            activation_name=self.activation_name,
            final_activation_name=self.final_activation_name,
            min_bounds=self.min_bounds,
            max_bounds=self.max_bounds,
        )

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
        }

    def forward(self, functional_parameters: torch.Tensor) -> torch.Tensor:
        device = next(self.encoder.parameters()).device
        functional_parameters_encoded = self.encoder(
            functional_parameters.to(device)
        )
        functional_parameters_decoded = self.decoder(
            functional_parameters_encoded
        )
        return functional_parameters_decoded

    def step_fn(
        self,
        input_par_batch,
        func_par_sampler,
        batch_size_func_par,
        loss_fn,
        functional_rhs: Poly_RHS | SpalartAllmaras_RHS | None = None,
        loss_weights=list[float],
    ):

        device = next(self.parameters()).device
        batch_func_par = func_par_sampler.sample(batch_size_func_par)
        pred_func_par = self(batch_func_par.to(device))
        loss_info = loss_fn(
            input_par_batch.to(device),
            batch_func_par.to(device),
            pred_func_par,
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
        batch_size_functional_parameters: int = 128,
        functional_rhs: Poly_RHS | SpalartAllmaras_RHS | None = None,
        functional_parameters_sampler: (
            FunctionalParametersSamplerArray
            | FunctionalParametersSamplerDistribution
            | None
        ) = None,
        test_data_loader: torch.utils.data.DataLoader | None = None,
        num_steps: int | None = None,
        num_steps_test: int | None = None,
        log_folder: str = "train_log",
        log_freq: int = 100,
        save_freq: int = 1000,
        trial=None,
        loss_weights: list[float] = [1.0, 1.0, 1.0, 1.0],
        kwargs={},
    ):

        # Device set up
        device_type = get_device_type()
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

        prepare_log(log_folder, self.loss_fn)
        if num_steps is not None:
            total_steps = num_steps
            num_epochs = num_steps // num_batch + 1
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
                batch_input_parameters = batch[0]
                batch_functional_parameters = (
                    functional_parameters_sampler.sample(
                        batch_size_functional_parameters
                    )
                )
                # Compute loss
                try:
                    loss_info = self.step_fn(
                        input_par_batch=batch[0],
                        func_par_sampler=functional_parameters_sampler,
                        batch_size_func_par=batch_size_functional_parameters,
                        loss_fn=self.loss_fn,
                        functional_rhs=functional_rhs,
                        loss_weights=loss_weights,
                    )

                    if self.loss_fn == moment_match_loss:
                        loss = loss_info[0]
                        loss_recons_func_par = loss_info[1]
                        loss_recons_out = loss_info[2]
                        loss_mean = loss_info[3]
                        loss_var = loss_info[4]
                        unweighted_loss_recons_func_par = loss_info[5]
                        unweighted_loss_recons_out = loss_info[6]
                        unweighted_loss_mean = loss_info[7]
                        unweighted_loss_var = loss_info[8]

                    elif self.loss_fn == wass_loss:
                        loss = loss_info[0]
                        loss_recons_func_par = loss_info[1]
                        loss_recons_out = loss_info[2]
                        loss_wass = loss_info[3]
                        unweighted_loss_recons_func_par = loss_info[4]
                        unweighted_loss_recons_out = loss_info[5]
                        unweighted_loss_wass = loss_info[6]

                    elif self.loss_fn == mse_loss:
                        loss = loss_info[0]
                        loss_recons_func_par = loss_info[1]
                        loss_recons_out = loss_info[2]
                        unweighted_loss_recons_func_par = loss_info[3]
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
                    log_prefix += f" FP = {to_logable(loss_recons_func_par)/to_logable(loss):.2f}"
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
                if trial is not None:
                    # Handle pruning based on the intermediate value.
                    if (
                        trial.should_prune()
                        or np.isnan(loss.item())
                        or np.isinf(loss.item())
                    ):
                        raise optuna.exceptions.TrialPruned()

            if test_data_loader is not None:
                test_loss = self.compute_test_loss(
                    test_data_loader=test_data_loader,
                    func_par_sampler=functional_parameters_sampler,
                    batch_size_func_par=batch_size_functional_parameters,
                    loss_fn=self.loss_fn,
                    functional_rhs=functional_rhs,
                    num_steps=num_steps_test,
                    verbose=False,
                    loss_weights=loss_weights,
                )
                log_training(
                    current_step,
                    list(test_loss),
                    log_folder,
                    filename="test_loss.csv",
                )
                self.train()
            else:
                test_loss = None
            if trial is not None:
                if test_loss is not None:
                    trial.report(test_loss, epoch)
                # Handle pruning based on the intermediate value.
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

        save_model(
            step=total_steps,
            model=self,
            log_folder=log_folder,
            suffix_bypass="final",
            save_model_attributes=False,
        )

    def compute_test_loss(
        self,
        test_data_loader: torch.utils.data.DataLoader,
        num_steps: int | None = None,
        func_par_sampler=None,
        batch_size_func_par=None,
        loss_fn=None,
        functional_rhs=None,
        verbose=True,
        loss_weights=[1.0, 1.0, 1.0, 1.0],
    ):
        # Device set up
        device_type = get_device_type()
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
        loss_recons_func_par_ave = 0
        loss_recons_out_ave = 0
        loss_mean_ave = 0
        loss_var_ave = 0
        loss_wass_ave = 0
        u_loss_recons_func_par_ave = 0
        u_loss_recons_out_ave = 0
        u_loss_mean_ave = 0
        u_loss_var_ave = 0
        u_loss_wass_ave = 0
        num_el = 0
        with torch.no_grad():
            for step, batch in enumerate(test_data_loader):
                current_step = step + 1
                loss_info = self.step_fn(
                    input_par_batch=batch[0],
                    func_par_sampler=func_par_sampler,
                    batch_size_func_par=batch_size_func_par,
                    loss_fn=loss_fn,
                    functional_rhs=functional_rhs,
                    loss_weights=loss_weights,
                )
                if self.loss_fn == moment_match_loss:
                    loss = loss_info[0]
                    loss_recons_func_par = loss_info[1]
                    loss_recons_out = loss_info[2]
                    loss_mean = loss_info[3]
                    loss_var = loss_info[4]
                    unweighted_loss_recons_func_par = loss_info[5]
                    unweighted_loss_recons_out = loss_info[6]
                    unweighted_loss_mean = loss_info[7]
                    unweighted_loss_var = loss_info[8]

                    loss_ave += to_logable(loss) * batch[0].shape[0]
                    loss_recons_func_par_ave += (
                        to_logable(loss_recons_func_par) * batch[0].shape[0]
                    )
                    loss_recons_out_ave += (
                        to_logable(loss_recons_out) * batch[0].shape[0]
                    )
                    loss_mean_ave += to_logable(loss_mean) * batch[0].shape[0]
                    loss_var_ave += to_logable(loss_var) * batch[0].shape[0]
                    u_loss_recons_func_par_ave += (
                        to_logable(unweighted_loss_recons_func_par)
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
                    loss_recons_func_par = loss_info[1]
                    loss_recons_out = loss_info[2]
                    loss_wass = loss_info[3]
                    unweighted_loss_recons_func_par = loss_info[4]
                    unweighted_loss_recons_out = loss_info[5]
                    unweighted_loss_wass = loss_info[6]

                    loss_ave += to_logable(loss) * batch[0].shape[0]
                    loss_recons_func_par_ave += (
                        to_logable(loss_recons_func_par) * batch[0].shape[0]
                    )
                    loss_recons_out_ave += (
                        to_logable(loss_recons_out) * batch[0].shape[0]
                    )
                    loss_wass_ave += to_logable(loss_wass) * batch[0].shape[0]
                    u_loss_recons_func_par_ave += (
                        to_logable(unweighted_loss_recons_func_par)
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
                    loss_recons_func_par = loss_info[1]
                    loss_recons_out = loss_info[2]
                    unweighted_loss_recons_func_par = loss_info[3]
                    unweighted_loss_recons_out = loss_info[4]

                    loss_ave += to_logable(loss) * batch[0].shape[0]
                    loss_recons_func_par_ave += (
                        to_logable(loss_recons_func_par) * batch[0].shape[0]
                    )
                    loss_recons_out_ave += (
                        to_logable(loss_recons_out) * batch[0].shape[0]
                    )
                    u_loss_recons_func_par_ave += (
                        to_logable(unweighted_loss_recons_func_par)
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
            loss_recons_func_par_ave /= num_el
            loss_recons_out_ave /= num_el
            loss_mean_ave /= num_el
            loss_var_ave /= num_el
            u_loss_recons_func_par_ave /= num_el
            u_loss_recons_out_ave /= num_el
            u_loss_mean_ave /= num_el
            u_loss_var_ave /= num_el
            return (
                loss_ave,
                loss_recons_func_par_ave,
                loss_recons_out_ave,
                loss_mean_ave,
                loss_var_ave,
                u_loss_recons_func_par_ave,
                u_loss_recons_out_ave,
                u_loss_mean_ave,
                u_loss_var_ave,
            )
        elif self.loss_fn == wass_loss:
            loss_ave /= num_el
            loss_recons_func_par_ave /= num_el
            loss_recons_out_ave /= num_el
            loss_wass_ave /= num_el
            u_loss_recons_func_par_ave /= num_el
            u_loss_recons_out_ave /= num_el
            u_loss_wass_ave /= num_el
            return (
                loss_ave,
                loss_recons_func_par_ave,
                loss_recons_out_ave,
                loss_wass_ave,
                u_loss_recons_func_par_ave,
                u_loss_recons_out_ave,
                u_loss_wass_ave,
            )
        elif self.loss_fn == mse_loss:
            loss_ave /= num_el
            loss_recons_func_par_ave /= num_el
            loss_recons_out_ave /= num_el
            u_loss_recons_func_par_ave /= num_el
            u_loss_recons_out_ave /= num_el
            return (
                loss_ave,
                loss_recons_func_par_ave,
                loss_recons_out_ave,
                u_loss_recons_func_par_ave,
                u_loss_recons_out_ave,
            )
