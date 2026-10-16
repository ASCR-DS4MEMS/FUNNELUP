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
import random
import time

import optuna
import sqlalchemy
import torch
from torch.utils.data import DataLoader, TensorDataset

from funnelup import logger
from funnelup.model.functional_encoder import FunctionalParametersEncoder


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
    sampler: optuna.samplers.BaseSampler | None = None,
    queued_params: dict | None = None,
) -> optuna.Study:
    """Run n_trials trials of a study (created, or resumed when it exists)
    backed by a sqlite file in storage_folder, then save the best
    hyperparameters of the study to ``{storage_folder}/best_params.json``.

    Several processes may run the same study at the same time (each calling
    run_study): they share the sqlite file, and each new trial uses the
    trials already completed by all of them.

    Parameters
    ----------
    objective : callable
        Optuna objective, trial -> value to minimize.
    study_name : str
        Name of the study and of its sqlite file.
    storage_folder : str
        Folder of the sqlite file and of best_params.json.
    n_trials : int
        Number of trials run by this call.
    sampler : optuna.samplers.BaseSampler or None
        Sampler of the hyperparameters; None: Optuna's default (TPE).
    queued_params : dict or None
        Hyperparameters of the first trial of a new study (warm start, e.g.
        the best hyperparameters of an earlier search); ignored when the
        study already has trials. None: the sampler chooses every trial.

    Returns
    -------
    study : optuna.Study
        The study, with the trials of every process.
    """
    os.makedirs(storage_folder, exist_ok=True)
    # Processes starting together may race to create the tables of a new
    # sqlite file: try again after a short random pause
    for attempt in range(10):
        try:
            # Wait up to 10 min for the sqlite lock held by another process
            storage = optuna.storages.RDBStorage(
                url=f"sqlite:///{os.path.join(storage_folder, study_name)}.db",
                engine_kwargs={"connect_args": {"timeout": 600}},
            )
            study = optuna.create_study(
                study_name=study_name,
                storage=storage,
                direction="minimize",
                load_if_exists=True,
                pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
                sampler=sampler,
            )
            break
        except sqlalchemy.exc.SQLAlchemyError:
            if attempt == 9:
                raise
            time.sleep(random.uniform(0.5, 2.0))
    if queued_params is not None and len(study.trials) == 0:
        study.enqueue_trial(queued_params)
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
