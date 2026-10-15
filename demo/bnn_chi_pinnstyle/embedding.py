"""
PINN-style variant of the bnn_chi mse embedding demo.

Differences with demo/bnn_chi/mse:
  - float64 precision everywhere (BNN posterior, model, sampler, data)
  - two-stage training: Adamax first, then a deterministic LBFGS
    refinement stage on a frozen subset of the data

Expected files (update paths below as needed):
  POSTERIOR_PATH  - .npz with keys mu, sigma  (shape 1501)
  DATA_PATH       - .npz with keys Xtrain, Ytrain  (already scaled)
"""

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from funnelup.functions.bnn_chi import BNN_CHI, BNN_CHI_Physical
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerDistribution,
)
from funnelup.model.functional_encoder import FunctionalParametersEncoder
from funnelup.model.loss import mse_loss

# --- configuration -----------------------------------------------------------
POSTERIOR_PATH = os.path.join(
    os.path.dirname(__file__),
    " .. ".strip(),
    " .. ".strip(),
    "bnn_utils",
    "bestLRM10D_posterior.npz",
)
DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    " .. ".strip(),
    " .. ".strip(),
    "bnn_utils",
    "Scaled_March16_KmeansOutput_AllCase_lrmScale_10D.npz",
)
LOG_FOLDER = os.path.join(os.path.dirname(__file__), "train_log")

DTYPE = torch.float64

# --- architecture ------------------------------------------------------------
N_WEIGHTS = 1501  # epistemic weight dimension
LATENT_DIM = 1  # dimension of the embedding
ENCODER_HIDDEN = [512, 256, 128]
ACTIVATION = "tanh"

# --- training ----------------------------------------------------------------
BATCH_SIZE_INPUT = 256  # batch size for input parameters (DataLoader)
BATCH_SIZE_FUNC_PAR = 64  # batch size for function parameters
NUM_EPOCHS = 10
LEARNING_RATE = 1e-3
LEARNING_RATE_END = 1e-5
LOG_FREQ = 100
SAVE_FREQ = 1000

# Two-stage training settings
LBFGS_STEP_FRACTION = 0.2  # LBFGS steps as a fraction of the Adamax steps
LBFGS_NUM_DATA = 4096  # data entries frozen in the LBFGS closure

# --- MSE loss weights: [w_func_par, w_output] --------------------------------
LOSS_WEIGHTS = [0.0, 1.0]


def main() -> None:
    # --- load BNN posterior ---------------------------------------------------
    print("Loading BNN posterior ...")
    bnn = BNN_CHI.from_file(POSTERIOR_PATH, dtype=DTYPE)
    posterior = torch.distributions.Independent(
        torch.distributions.Normal(bnn.posterior_mu, bnn.posterior_sigma),
        reinterpreted_batch_ndims=1,
    )
    func_par_sampler = StochasticParametersSamplerDistribution(
        posterior, dtype=DTYPE
    )
    bnn_physical = BNN_CHI_Physical(bnn)

    # --- load input features --------------------------------------------------
    print("Loading input features ...")
    ds = np.load(DATA_PATH)
    x = torch.from_numpy(ds["Xtrain"].astype(np.float64))[::10]  # (N, 10)
    y = torch.from_numpy(ds["Ytrain"].astype(np.float64))[::10]  # (N, 1)

    # 90/10 train/test split (deterministic)
    n_total = len(x)
    n_train = int(0.9 * n_total)
    x_train, y_train = x[:n_train], y[:n_train]
    x_test, y_test = x[n_train:], y[n_train:]

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=BATCH_SIZE_INPUT,
        shuffle=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        TensorDataset(x_test, y_test),
        batch_size=BATCH_SIZE_INPUT,
        shuffle=False,
    )
    print(f"  Train: {len(x_train)}  Test: {len(x_test)}")

    # --- build encoder ----------------------------------------------------------
    model = FunctionalParametersEncoder(
        data_dim=N_WEIGHTS,
        latent_dim=LATENT_DIM,
        hidden_units=ENCODER_HIDDEN,
        activation_name=ACTIVATION,
        loss_fn=mse_loss,
        dtype=DTYPE,
    )

    # --- train ------------------------------------------------------------------
    num_steps_adamax = NUM_EPOCHS * len(train_loader)
    num_steps_lbfgs = int(LBFGS_STEP_FRACTION * num_steps_adamax)
    model.train_model(
        train_data_loader=train_loader,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        learning_rate_end=LEARNING_RATE_END,
        batch_size_stochastic_parameters=BATCH_SIZE_FUNC_PAR,
        functional_rhs=bnn_physical,
        stochastic_parameters_sampler=func_par_sampler,
        test_data_loader=test_loader,
        log_folder=LOG_FOLDER,
        log_freq=LOG_FREQ,
        save_freq=SAVE_FREQ,
        loss_weights=LOSS_WEIGHTS,
        num_steps_lbfgs=num_steps_lbfgs,
        lbfgs_num_data=LBFGS_NUM_DATA,
    )
    print(f"Training complete. Logs in {LOG_FOLDER}")


if __name__ == "__main__":
    main()
