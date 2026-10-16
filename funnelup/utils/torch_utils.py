import os
import pickle
from numbers import Real
from pathlib import Path

import numpy as np
import torch

from funnelup import logger
from funnelup.model.loss import moment_match_loss, mse_loss, wass_loss


def to_logable(value):
    if isinstance(value, torch.Tensor):
        if value.requires_grad:
            return float(value.detach())
        else:
            return float(value)
    elif isinstance(value, np.ndarray):
        return float(value)
    elif isinstance(value, Real):
        return value


def get_num_parameters(model: torch.nn.Module):
    """
    Returns the number of trainable parameters in a model of type nn.Module
    :param model: nn.Module containing trainable parameters
    :return: number of trainable parameters in model
    """
    num_parameters = 0
    for parameter in model.parameters():
        num_parameters += torch.numel(parameter)
    return num_parameters


def get_device_type(enable_cuda=True, enable_mps=True):
    # Move model on GPU if available. Otherwise MPS if possible. Otherwise CPU
    if torch.cuda.is_available() and enable_cuda:
        device_type = "cuda"
    elif torch.backends.mps.is_available() and enable_mps:
        device_type = "mps"
    else:
        device_type = "cpu"
    return device_type


def prepare_log(log_folder, loss_fn=moment_match_loss):
    log_dir = Path(log_folder)
    log_dir.mkdir(parents=True, exist_ok=True)
    train_loss_filename = os.path.join(log_folder, "train_loss.csv")
    test_loss_filename = os.path.join(log_folder, "test_loss.csv")
    try:
        os.remove(train_loss_filename)
    except:
        pass
    try:
        os.remove(test_loss_filename)
    except:
        pass
    if loss_fn == moment_match_loss:
        header = "step;loss;mae_stochastic_parameters;mae_out;mom1;mom2;unweighted_mae_stochastic_parameters;unweighted_mae_out;unweighted_mom1;unweighted_mom2"
    elif loss_fn == wass_loss:
        header = "step;loss;mae_stochastic_parameters;mae_out;wass;unweighted_mae_stochastic_parameters;unweighted_mae_out;unweighted_wass"
    elif loss_fn == mse_loss:
        header = "step;loss;mse_stochastic_parameters;mse_out;unweighted_mse_stochastic_parameters;unweighted_mse_out"
    f = open(train_loss_filename, "a+")
    f.write(f"{header}\n")
    f.close()
    # The test log also has L_inf (see compute_test_loss)
    test_header = f"{header};unweighted_linf_out"
    f = open(test_loss_filename, "a+")
    f.write(f"{test_header}\n")
    f.close()
    return


def log_training(step, loss, log_folder, filename="loss.csv"):
    filename = os.path.join(log_folder, filename)
    f = open(filename, "a+")
    if not isinstance(loss, list):
        f.write(f"{int(step)};{to_logable(loss)}\n")
    else:
        string_val = f"{int(step)}"
        for element in loss:
            string_val += f";{to_logable(element)}"
        string_val += "\n"
        f.write(string_val)
    f.close()
    return


def save_model(
    model: torch.nn.Module,
    log_folder: str = ".",
    step: int | str | None = "dummy",
    suffix_bypass: str | None = None,
    prefix: str = "model",
    save_model_attributes: bool = True,
    attributes_dict: dict | None = None,
):
    # Get current model device
    current_device = next(model.parameters()).device

    # Save model on cpu
    model = model.to(torch.device("cpu"))
    if suffix_bypass is None:
        suffix = f"{step}"
    else:
        suffix = f"{suffix_bypass}"

    logger.debug(f"Saving model at {log_folder}")

    log_dir = Path(log_folder)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Save model weights
    torch.save(
        model.state_dict(),
        os.path.join(log_folder, f"{prefix}_{suffix}.pt"),
    )

    model = model.to(current_device)

    if save_model_attributes and attributes_dict is not None:
        with open(
            os.path.join(log_folder, f"{prefix}_attributes.pkl"), "wb"
        ) as f:
            pickle.dump(attributes_dict, f)

    # Put model back where it was
    model = model.to(current_device)


def load_model(model, state_dict_file, device_type=None):
    if not os.path.exists(state_dict_file):
        logger.warning(
            f"Tried to load model {state_dict_file}, but could not find it"
        )
    else:
        logger.info(f"Loading model {state_dict_file}")

    model.load_state_dict(torch.load(state_dict_file, weights_only=True))
    return model


def find_best_checkpoint(log_folder: str, prefix: str = "model") -> str:
    """Path of the checkpoint with the lowest test loss in a training log.

    Reads ``test_loss.csv`` (written by ``train_model``) and returns the
    saved checkpoint closest to the best step. When the best step is the
    last one recorded, ``{prefix}_final.pt`` is returned if it exists
    (falling back to the latest numbered checkpoint, e.g. when training was
    interrupted).
    """
    test_loss = np.loadtxt(
        os.path.join(log_folder, "test_loss.csv"), delimiter=";", skiprows=1
    )
    if test_loss.ndim == 1:
        test_loss = test_loss[np.newaxis, :]
    best_ind = np.argmin(test_loss[:, 1])

    checkpoint_steps = np.array(
        [
            int(fn[len(prefix) + 1 : fn.index(".pt")])
            for fn in os.listdir(log_folder)
            if fn.startswith(f"{prefix}_")
            and fn.endswith(".pt")
            and fn[len(prefix) + 1 : fn.index(".pt")].isdigit()
        ]
    )

    if best_ind == test_loss.shape[0] - 1:
        final_path = os.path.join(log_folder, f"{prefix}_final.pt")
        if os.path.exists(final_path):
            return final_path
        # Training interrupted before the final save - use latest checkpoint
        return os.path.join(
            log_folder, f"{prefix}_{checkpoint_steps.max()}.pt"
        )

    best_step = test_loss[best_ind, 0]
    closest = checkpoint_steps[np.argmin(abs(checkpoint_steps - best_step))]
    return os.path.join(log_folder, f"{prefix}_{closest}.pt")
