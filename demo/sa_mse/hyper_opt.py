"""
Optuna hyperparameter optimization for the Spalart-Allmaras mse embedding,
at fixed latent dimension and loss weights (see funnelup.model.hyper_opt for
the search space).

Only the first training stage of embedding.py (default g_clamp_val) is
optimized; the g_clamp_val continuation stages are left out of the search.

Run: python hyper_opt.py
Results: hyper_opt/sa_mse.db (resumable) and hyper_opt/best_params.json
"""

import os

import numpy as np
import torch
from embedding import make_input_parameters, make_posterior
from sklearn.model_selection import train_test_split

from funnelup.functions.sa import SpalartAllmaras_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from funnelup.model.hyper_opt import make_objective, run_study
from funnelup.model.loss import mse_loss

# Fixed settings, matching embedding.py
LATENT_DIM = 1
LOSS_WEIGHTS = [0.0, 10000.0]
MIN_BOUNDS = torch.Tensor(np.array([0.6, 0.125, -1.0, 0.001, 1.75]))
MAX_BOUNDS = torch.Tensor(np.array([1.0, 0.14, 1.0, 0.4, 2.5]))

N_TRIALS = 50
NUM_STEPS = 6000  # Adamax steps per trial (fair across batch sizes)
LOG_ROOT = os.path.join(os.path.dirname(__file__), "hyper_opt")


def main() -> None:
    posterior = make_posterior()
    func_par_sampler = StochasticParametersSamplerArray(posterior)

    input_parameters = make_input_parameters()
    x_train, x_test = train_test_split(input_parameters, shuffle=True)

    objective = make_objective(
        data_dim=posterior.shape[1],
        latent_dim=LATENT_DIM,
        loss_fn=mse_loss,
        loss_weights=LOSS_WEIGHTS,
        functional_rhs=SpalartAllmaras_RHS(Re_tau_round=5200),
        stochastic_parameters_sampler=func_par_sampler,
        x_train=torch.from_numpy(x_train).float(),
        x_test=torch.from_numpy(x_test).float(),
        num_epochs=1,  # ignored: NUM_STEPS caps the training length
        num_steps=NUM_STEPS,
        log_root=LOG_ROOT,
        final_activation_name="bounded",
        min_bounds=MIN_BOUNDS,
        max_bounds=MAX_BOUNDS,
    )
    run_study(
        objective,
        study_name="sa_mse",
        storage_folder=LOG_ROOT,
        n_trials=N_TRIALS,
    )


if __name__ == "__main__":
    main()
