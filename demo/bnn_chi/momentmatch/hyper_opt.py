"""
Optuna hyperparameter optimization for the momentmatch embedding, at fixed
latent dimension and loss weights (see funnelup.model.hyper_opt for the search
space).

Run: python hyper_opt.py
Results: hyper_opt/momentmatch.db (resumable) and hyper_opt/best_params.json
"""

import os

import numpy as np
import torch
from embedding import (
    DATA_PATH,
    LATENT_DIM,
    LOSS_WEIGHTS,
    N_WEIGHTS,
    POSTERIOR_PATH,
)

from funnelup.functions.bnn_chi import BNN_CHI, BNN_CHI_Physical
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerDistribution,
)
from funnelup.model.hyper_opt import make_objective, run_study
from funnelup.model.loss import moment_match_loss

N_TRIALS = 50
NUM_EPOCHS = 10
N_TEST_MAX = 20000  # cap on test points, keeps trials comparable and cheap
LOG_ROOT = os.path.join(os.path.dirname(__file__), "hyper_opt")


def main() -> None:
    bnn = BNN_CHI.from_file(POSTERIOR_PATH)
    posterior = torch.distributions.Independent(
        torch.distributions.Normal(bnn.posterior_mu, bnn.posterior_sigma),
        reinterpreted_batch_ndims=1,
    )
    func_par_sampler = StochasticParametersSamplerDistribution(posterior)
    functional_rhs = BNN_CHI_Physical(bnn)

    ds = np.load(DATA_PATH)
    x = torch.from_numpy(ds["Xtrain"].astype(np.float32))[::10]  # (N, 10)
    n_train = int(0.9 * len(x))

    objective = make_objective(
        data_dim=N_WEIGHTS,
        latent_dim=LATENT_DIM,
        loss_fn=moment_match_loss,
        loss_weights=LOSS_WEIGHTS,
        functional_rhs=functional_rhs,
        stochastic_parameters_sampler=func_par_sampler,
        x_train=x[:n_train],
        x_test=x[n_train:][:N_TEST_MAX],
        num_epochs=NUM_EPOCHS,
        log_root=LOG_ROOT,
    )
    run_study(
        objective,
        study_name="momentmatch",
        storage_folder=LOG_ROOT,
        n_trials=N_TRIALS,
    )


if __name__ == "__main__":
    main()
