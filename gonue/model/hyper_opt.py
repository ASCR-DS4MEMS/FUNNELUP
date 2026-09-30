"""
Optuna hyperparameter optimization for FunctionalParametersEncoder training.

The search space is shared by all demos (loss weights and latent dimension
stay fixed, set by the caller):

* ``start_units_hidden``: powers of 2 in [32, 1024]
* ``num_hidden``: integer in [1, 4]; the encoder hidden units start at
  ``start_units_hidden`` and decrease by a factor 2 at every layer
* ``batch_size_input``: powers of 2 in [32, 2048]
* ``batch_size_stochastic_parameters``: powers of 2 in [32, 256]
* ``learning_rate``: log-uniform in [1e-4, 1e-2];
  ``learning_rate_end = learning_rate / 100``
* ``use_lbfgs``: boolean; when True the LBFGS refinement stage runs for 100
  steps on 10% of the training data, when False it is skipped

Typical usage in a demo (see e.g. demo/bnn_chi/mse/hyper_opt.py):

    objective = make_objective(data_dim=..., latent_dim=..., ...)
    run_study(objective, study_name="mse", storage_folder="hyper_opt",
              n_trials=50)
"""

import json
import os

import optuna
import torch
from torch.utils.data import DataLoader, TensorDataset

from gonue import logger
from gonue.model.functional_encoder import FunctionalParametersEncoder


def sample_hyperparameters(trial: optuna.Trial) -> dict:
    """Draw one hyperparameter set from the shared search space."""
    start_units = trial.suggest_categorical(
        "start_units_hidden", [32, 64, 128, 256, 512, 1024]
    )
    num_hidden = trial.suggest_int("num_hidden", 1, 4)
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    return {
        "hidden_units": [start_units // 2**i for i in range(num_hidden)],
        "batch_size_input": trial.suggest_categorical(
            "batch_size_input", [32, 64, 128, 256, 512, 1024, 2048]
        ),
        "batch_size_stochastic_parameters": trial.suggest_categorical(
            "batch_size_stochastic_parameters", [32, 64, 128, 256]
        ),
        "learning_rate": learning_rate,
        "learning_rate_end": learning_rate / 100.0,
        "use_lbfgs": trial.suggest_categorical("use_lbfgs", [False, True]),
    }


def make_objective(
    data_dim: int,
    latent_dim: int,
    loss_fn,
    loss_weights: list[float],
    functional_rhs,
    stochastic_parameters_sampler,
    x_train: torch.Tensor,
    x_test: torch.Tensor,
    num_epochs: int,
    log_root: str,
    activation_name: str = "tanh",
    final_activation_name: str = "identity",
    min_bounds: torch.Tensor | None = None,
    max_bounds: torch.Tensor | None = None,
    num_steps: int | None = None,
):
    """Build an Optuna objective that trains one encoder per trial and
    returns its final test loss.

    Each trial logs to ``{log_root}/trial_{number}``. ``num_steps`` caps the
    Adamax steps per trial (None: ``num_epochs`` full epochs).
    """

    def objective(trial: optuna.Trial) -> float:
        pars = sample_hyperparameters(trial)
        train_loader = DataLoader(
            TensorDataset(x_train),
            batch_size=pars["batch_size_input"],
            shuffle=True,
            drop_last=True,
        )
        test_loader = DataLoader(
            TensorDataset(x_test),
            batch_size=pars["batch_size_input"],
            shuffle=False,
        )
        model = FunctionalParametersEncoder(
            data_dim=data_dim,
            latent_dim=latent_dim,
            hidden_units=pars["hidden_units"],
            activation_name=activation_name,
            final_activation_name=final_activation_name,
            loss_fn=loss_fn,
            min_bounds=min_bounds,
            max_bounds=max_bounds,
        )
        model.train_model(
            train_data_loader=train_loader,
            num_epochs=num_epochs,
            num_steps=num_steps,
            learning_rate=pars["learning_rate"],
            learning_rate_end=pars["learning_rate_end"],
            batch_size_stochastic_parameters=pars[
                "batch_size_stochastic_parameters"
            ],
            functional_rhs=functional_rhs,
            stochastic_parameters_sampler=stochastic_parameters_sampler,
            test_data_loader=test_loader,
            log_folder=os.path.join(log_root, f"trial_{trial.number}"),
            log_freq=100,
            save_freq=10**9,
            trial=trial,
            loss_weights=loss_weights,
            num_steps_lbfgs=100 if pars["use_lbfgs"] else 0,
            lbfgs_num_data=int(0.1 * len(x_train)),
        )
        test_loss = model.compute_test_loss(
            test_data_loader=test_loader,
            stochastic_parameters_sampler=stochastic_parameters_sampler,
            batch_size_stochastic_parameters=pars[
                "batch_size_stochastic_parameters"
            ],
            loss_fn=loss_fn,
            functional_rhs=functional_rhs,
            verbose=False,
            loss_weights=loss_weights,
        )
        return float(test_loss[0])

    return objective


def run_study(
    objective,
    study_name: str,
    storage_folder: str,
    n_trials: int,
) -> optuna.Study:
    """Run (or resume) a study backed by a sqlite file in storage_folder.

    The best hyperparameters are printed and saved to
    ``{storage_folder}/best_params.json``.
    """
    os.makedirs(storage_folder, exist_ok=True)
    storage = f"sqlite:///{os.path.join(storage_folder, study_name)}.db"
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
    )
    study.optimize(objective, n_trials=n_trials)

    logger.info(f"Best test loss = {study.best_value:.6g}")
    logger.info(f"Best hyperparameters = {study.best_params}")
    best_params_path = os.path.join(storage_folder, "best_params.json")
    with open(best_params_path, "w") as f:
        json.dump(
            {"best_value": study.best_value, "best_params": study.best_params},
            f,
            indent=2,
        )
    logger.info(f"Saved best parameters to {best_params_path}")
    return study
