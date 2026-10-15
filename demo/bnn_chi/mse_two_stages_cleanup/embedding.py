"""
Two-stage goal-oriented embedding of the epistemic BNN fluctuations,
anchored at the posterior-mean weights.

Stage 1: the BNN at the posterior-mean weights carries the mean chi.
Stage 2: a FunctionalParametersEncoder is trained on standardized weight
fluctuations v = (w - w_mean) / sigma ~ N(0, I) through BNN_CHI_Fluctuation:

    rhs(v, x) = chi(w_mean + sigma * v, x) - chi(w_mean, x)

The mse_loss applies this RHS to both the sampled and the decoded v, which
is exactly the anchored two-stage objective: the mean is carried by stage 1
and the autoencoder capacity is spent only on the epistemic fluctuation.

Run: python embedding.py

Expected files (update paths below as needed):
  POSTERIOR_PATH  - .npz with keys mu, sigma  (shape 1501)
  DATA_PATH       - .npz with keys Xtrain, Ytrain  (already scaled)
"""

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from funnelup.functions.bnn_chi import BNN_CHI, BNN_CHI_Physical
from funnelup.functions.bnn_chi_fluctuation import BNN_CHI_Fluctuation
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerDistribution,
)
from funnelup.model.functional_encoder import FunctionalParametersEncoder
from funnelup.model.loss import mse_loss

# ── configuration ─────────────────────────────────────────────────────────────
POSTERIOR_PATH = os.path.join(
    os.path.dirname(__file__),
    " .. ".strip(),
    " .. ".strip(),
    " .. ".strip(),
    "bnn_utils",
    "bestLRM10D_posterior.npz",
)
DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    " .. ".strip(),
    " .. ".strip(),
    " .. ".strip(),
    "bnn_utils",
    "Scaled_March16_KmeansOutput_AllCase_lrmScale_10D.npz",
)
LOG_FOLDER = os.path.join(os.path.dirname(__file__), "train_log")

# ── architecture ───────────────────────────────────────────────────────────────
N_WEIGHTS = 1501  # epistemic weight dimension
LATENT_DIM = 1  # dimension of the embedding
ENCODER_HIDDEN = [512, 256, 128]
ACTIVATION = "tanh"

# ── training ───────────────────────────────────────────────────────────────────
BATCH_SIZE_INPUT = 2048  # batch size for input parameters (DataLoader)
BATCH_SIZE_FUNC_PAR = 64  # batch size for function parameters
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
LEARNING_RATE_END = 1e-6
LOG_FREQ = 100
SAVE_FREQ = 1000

# ── MSE loss weights: [w_func_par, w_output] ───────────────────────────────────
# The physical-space fluctuation of chi has variance ~ 6e-7, so the output
# term is scaled to make the loss O(1). The func_par term compares decoded to
# sampled standardized fluctuations; it is logged but not trained on.
LOSS_WEIGHTS = [0.0, 1.0e6]


def main() -> None:
    print("Setting up fluctuation RHS (mean model at posterior mean) ...")
    bnn = BNN_CHI.from_file(POSTERIOR_PATH)
    functional_rhs = BNN_CHI_Fluctuation(BNN_CHI_Physical(bnn))

    # The autoencoder works on standardized fluctuations, so it samples from
    # a standard normal.
    posterior_std = torch.distributions.Independent(
        torch.distributions.Normal(
            torch.zeros(N_WEIGHTS), torch.ones(N_WEIGHTS)
        ),
        reinterpreted_batch_ndims=1,
    )
    func_par_sampler = StochasticParametersSamplerDistribution(posterior_std)

    # ── load input features ────────────────────────────────────────────────────
    print("Loading input features ...")
    ds = np.load(DATA_PATH)
    x = torch.from_numpy(ds["Xtrain"].astype(np.float32))[::10]  # (N, 10)
    y = torch.from_numpy(ds["Ytrain"].astype(np.float32))[::10]  # (N, 1)

    # 90/10 train/test split (deterministic)
    n_train = int(0.9 * len(x))
    train_loader = DataLoader(
        TensorDataset(x[:n_train], y[:n_train]),
        batch_size=BATCH_SIZE_INPUT,
        shuffle=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        TensorDataset(x[n_train:], y[n_train:]),
        batch_size=BATCH_SIZE_INPUT,
        shuffle=False,
    )
    print(f"  Train: {n_train}  Test: {len(x) - n_train}")

    # ── build encoder ──────────────────────────────────────────────────────────
    model = FunctionalParametersEncoder(
        data_dim=N_WEIGHTS,
        latent_dim=LATENT_DIM,
        hidden_units=ENCODER_HIDDEN,
        activation_name=ACTIVATION,
        loss_fn=mse_loss,
    )

    # ── train ──────────────────────────────────────────────────────────────────
    model.train_model(
        train_data_loader=train_loader,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        learning_rate_end=LEARNING_RATE_END,
        batch_size_stochastic_parameters=BATCH_SIZE_FUNC_PAR,
        functional_rhs=functional_rhs,
        stochastic_parameters_sampler=func_par_sampler,
        test_data_loader=test_loader,
        log_folder=LOG_FOLDER,
        log_freq=LOG_FREQ,
        save_freq=SAVE_FREQ,
        loss_weights=LOSS_WEIGHTS,
    )
    print(f"Training complete. Logs in {LOG_FOLDER}")


if __name__ == "__main__":
    main()
