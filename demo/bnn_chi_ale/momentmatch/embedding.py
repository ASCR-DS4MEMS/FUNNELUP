"""
Goal-oriented embedding of the BNN_CHI_ALE joint parameter space.

Trains a FunctionalParametersEncoder to compress the 1523-dimensional joint
"""

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from funnelup.functions.bnn_chi_ale import BNN_CHI_ALE
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerDistribution,
)
from funnelup.model.functional_encoder import FunctionalParametersEncoder
from funnelup.model.loss import moment_match_loss

# -- configuration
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

# -- architecture
N_PARAMS = 1523
LATENT_DIM = 1
ENCODER_HIDDEN = [512, 256, 128]
ACTIVATION = "tanh"

# -- training
BATCH_SIZE_INPUT = 2048
BATCH_SIZE_FUNC_PAR = 256
NUM_EPOCHS = 10
LEARNING_RATE = 1e-3
LEARNING_RATE_END = 1e-5
LOG_FREQ = 100
SAVE_FREQ = 1000

# Moment-match loss weights: [w_func_par, w_output, w_mean, w_std]
# Same as bnn_chi/momentmatch but w_std is 100x smaller (1e6 -> 1e4) because
# the ALE predictions have larger total std, keeping the std term from dominating.
LOSS_WEIGHTS = [0.0, 0.0, 1.0, 10000.0]


def main() -> None:
    # -- load BNN_CHI_ALE and build joint sampler
    print("Loading BNN_CHI_ALE ...")
    bnn_ale = BNN_CHI_ALE.from_file(POSTERIOR_PATH)
    joint = bnn_ale.make_joint_posterior()
    func_par_sampler = StochasticParametersSamplerDistribution(joint)

    # -- load input features
    print("Loading input features ...")
    ds = np.load(DATA_PATH)
    x = torch.from_numpy(ds["Xtrain"].astype(np.float32))
    y = torch.from_numpy(ds["Ytrain"].astype(np.float32))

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

    # -- build encoder
    model = FunctionalParametersEncoder(
        data_dim=N_PARAMS,
        latent_dim=LATENT_DIM,
        hidden_units=ENCODER_HIDDEN,
        activation_name=ACTIVATION,
        loss_fn=moment_match_loss,
    )

    # -- train
    model.train_model(
        train_data_loader=train_loader,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        learning_rate_end=LEARNING_RATE_END,
        batch_size_stochastic_parameters=BATCH_SIZE_FUNC_PAR,
        functional_rhs=bnn_ale,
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
