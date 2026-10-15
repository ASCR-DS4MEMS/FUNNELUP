import os

import numpy as np
import optuna
import torch

from cases.common.data_loaders import make_data_loader
from cases.common.seeding import set_seed
from funnelup.model.functional_encoder import FunctionalParametersEncoder
from funnelup.utils.torch_utils import load_model

# Ranges narrowed around the best trials of the first Burgers HPO (n_feat 1
# and 5, 50 trials each); the previous ranges are commented next to them
# POWERS_OF_2 = [128, 256, 512, 1024]
POWERS_OF_2 = [128, 256, 512]


def sample_hyperparameters(trial: optuna.Trial) -> dict:
    """Draw one hyperparameter set: the hidden units start at
    start_units_hidden and halve at each of the num_hidden layers.

    Parameters
    ----------
    trial : optuna.Trial
        Optuna trial (optuna.trial.FixedTrial to rebuild a set).

    Returns
    -------
    hyperparameters : dict
        ``hidden_units``, ``learning_rate``, ``learning_rate_end``,
        ``batch_size_features`` and ``batch_size_stochastic_parameters``.
    """
    start_units = trial.suggest_categorical(
        "start_units_hidden", [32, 64, 128, 256]
    )
    # num_hidden = trial.suggest_int("num_hidden", 1, 4)
    num_hidden = trial.suggest_int("num_hidden", 2, 4)
    hidden_units = []
    for i_layer in range(num_hidden):
        hidden_units.append(start_units // 2**i_layer)
    # learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    learning_rate = trial.suggest_float("learning_rate", 2e-4, 5e-3, log=True)
    hyperparameters = {
        "hidden_units": hidden_units,
        "learning_rate": learning_rate,
        "learning_rate_end": learning_rate / 100.0,
        "batch_size_features": trial.suggest_categorical(
            "batch_size_features", POWERS_OF_2
        ),
        "batch_size_stochastic_parameters": trial.suggest_categorical(
            "batch_size_stochastic_parameters", POWERS_OF_2
        ),
    }
    return hyperparameters


def make_objective(
    train_feature_parameters: np.ndarray,
    test_feature_parameters: np.ndarray,
    train_sampler,
    test_stochastic_parameters: np.ndarray,
    lbfgs_stochastic_parameters: np.ndarray,
    functional_rhs,
    loss_fn,
    loss_weights: list[float],
    latent_dim: int,
    min_bounds: np.ndarray | None,
    max_bounds: np.ndarray | None,
    num_steps_adam: int,
    num_steps_lbfgs: int,
    lbfgs_num_data: int | None,
    log_root: str,
    seed: int,
    enable_mps: bool,
    enable_cuda: bool,
    activation_name: str = "tanh",
    data_dim: int | None = None,
    stochastic_mean: np.ndarray | None = None,
    stochastic_std: np.ndarray | None = None,
):
    """Build an Optuna objective that trains one encoder per trial.

    Each trial draws hyperparameters with sample_hyperparameters and logs
    to ``{log_root}/trial_{number}``.

    Parameters
    ----------
    train_feature_parameters : np.ndarray
        Training features, synthetic ones included, shape (n_train, n_s).
    test_feature_parameters : np.ndarray
        Test features, shape (n_test, n_s).
    train_sampler : StochasticParametersSamplerDistribution
        Sampler of the training stochastic parameters.
    test_stochastic_parameters : np.ndarray
        Fixed test stochastic parameters, all used for every test batch,
        shape (n_test, D).
    lbfgs_stochastic_parameters : np.ndarray
        Stochastic parameters of the LBFGS stage, shape (n_lbfgs, D).
    functional_rhs : torch.nn.Module
        Intermediate quantity chi.
    loss_fn : callable
        Training loss.
    loss_weights : list[float]
        Weights of the loss terms.
    latent_dim : int
        Dimension of the embedding.
    min_bounds : np.ndarray or None
        Lower bounds of the decoded stochastic parameters. None (with
        max_bounds None): unbounded decoder output (identity activation).
    max_bounds : np.ndarray or None
        Upper bounds of the decoded stochastic parameters.
    num_steps_adam : int
        Number of Adamax steps.
    num_steps_lbfgs : int
        Number of LBFGS steps.
    lbfgs_num_data : int | None
        Training features used by LBFGS (None: all).
    log_root : str
        Folder of the trial logs.
    seed : int
        Seed set before each trial.
    enable_mps : bool
        Allow the MPS backend.
    enable_cuda : bool
        Allow the CUDA backend.
    activation_name : str
        Hidden-layer activation.
    data_dim : int or None
        Dimension D of the stochastic parameters; None: from min_bounds.
    stochastic_mean, stochastic_std : np.ndarray or None
        Mean and standard deviation of p_xi, shape (D,): standardization of
        xi carried by the model (None: none).

    Returns
    -------
    objective : callable
        Optuna objective, trial -> best test loss.
    """

    assert (min_bounds is None) == (
        max_bounds is None
    ), "give both decoder bounds or neither"
    if data_dim is None:
        n_stochastic_parameters = min_bounds.shape[0]
    else:
        n_stochastic_parameters = data_dim

    def objective(trial: optuna.Trial) -> float:
        pars = sample_hyperparameters(trial)
        # No hidden layer can be smaller than bottleneck
        # If that's the case, we reject the sample
        if min(pars["hidden_units"]) < latent_dim:
            raise optuna.TrialPruned(
                f"hidden units {pars['hidden_units']} narrower than "
                f"latent_dim {latent_dim}"
            )
        log_folder = os.path.join(log_root, f"trial_{trial.number}")
        train_data_loader = make_data_loader(
            train_feature_parameters, pars["batch_size_features"], shuffle=True
        )
        test_data_loader = make_data_loader(
            test_feature_parameters, pars["batch_size_features"], shuffle=False
        )

        set_seed(seed)
        model_kwargs = {
            "data_dim": n_stochastic_parameters,
            "latent_dim": latent_dim,
            "hidden_units": pars["hidden_units"],
            "activation_name": activation_name,
            "loss_fn": loss_fn,
        }
        if stochastic_mean is not None:
            model_kwargs["stochastic_mean"] = torch.Tensor(stochastic_mean)
            model_kwargs["stochastic_std"] = torch.Tensor(stochastic_std)
        if min_bounds is not None:
            model_kwargs["final_activation_name"] = "bounded"
            model_kwargs["min_bounds"] = torch.Tensor(min_bounds)
            model_kwargs["max_bounds"] = torch.Tensor(max_bounds)
        model = FunctionalParametersEncoder(**model_kwargs)
        model.train_model(
            train_data_loader=train_data_loader,
            # num_epochs is recomputed by train_model from num_steps
            num_epochs=1,
            num_steps=num_steps_adam,
            learning_rate=pars["learning_rate"],
            learning_rate_end=pars["learning_rate_end"],
            batch_size_stochastic_parameters=pars[
                "batch_size_stochastic_parameters"
            ],
            functional_rhs=functional_rhs,
            stochastic_parameters_sampler=train_sampler,
            test_data_loader=test_data_loader,
            log_folder=log_folder,
            log_freq=100,
            save_freq=10**9,
            enable_mps=enable_mps,
            enable_cuda=enable_cuda,
            # No report to Optuna and no pruning: with one report per epoch,
            # each should_prune re-reads all reported values from the sqlite
            # study, which dominated the cost of the small-n_feat trials
            # trial=trial,
            loss_weights=loss_weights,
            num_steps_lbfgs=num_steps_lbfgs,
            lbfgs_num_data=lbfgs_num_data,
            test_stochastic_parameters=torch.from_numpy(
                test_stochastic_parameters
            ),
            lbfgs_stochastic_parameters=torch.from_numpy(
                lbfgs_stochastic_parameters
            ),
        )

        best_model = load_model(
            FunctionalParametersEncoder(**model_kwargs),
            os.path.join(log_folder, "model_best.pt"),
        )
        test_loss = best_model.compute_test_loss(
            test_data_loader=test_data_loader,
            loss_fn=loss_fn,
            functional_rhs=functional_rhs,
            verbose=False,
            loss_weights=loss_weights,
            enable_mps=enable_mps,
            enable_cuda=enable_cuda,
            stochastic_parameters=torch.from_numpy(test_stochastic_parameters),
        )
        return float(test_loss[0])

    return objective
