import json
import os
import shutil

import numpy as np
import optuna
import torch

from demo.common.data_loaders import make_data_loader
from demo.common.hpo import sample_hyperparameters
from demo.common.normalization import (
    chi_variance_over_xi,
    normalized_loss_weights,
)
from demo.common.pipeline import LOSSES, step_path
from demo.common.seeding import set_seed
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.functions.bnn_chi_ale import BNN_CHI_ALE
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerDistribution,
)
from funnelup.model.functional_encoder import FunctionalParametersEncoder
from paper_cases.bnn_common.data import posterior_stochastic_parameter_file
from paper_cases.bnn_common.training import (
    load_training_data,
    method_arguments,
)

LEARNED_METHODS = ["mse"]


def main():
    args = method_arguments(
        "Train the embedding of one method", LEARNED_METHODS
    )
    inp = ri.basic_input(args.recipe)
    assert (
        inp.loss in LOSSES
    ), f"loss {inp.loss}: only mse (LOSSES in demo/common/pipeline.py)"
    data_recipe = step_path(args.recipe, inp.data_recipe)
    functional_rhs = BNN_CHI_ALE.from_file(
        posterior_stochastic_parameter_file(data_recipe)
    )
    # p_xi: mean-field Gaussian of the 1523 parameters (shared hidden
    # weights, mu- and sigma-head output layers, w_ale ~ N(0, 1))
    p_xi = functional_rhs.make_joint_posterior().base_dist
    mu = p_xi.loc.numpy().astype(np.float64)
    sigma = p_xi.scale.numpy().astype(np.float64)
    data = load_training_data(data_recipe, inp, mu, sigma)
    # Training loss normalized by E_s[Var_xi(chi)] (fixed LBFGS xi x training
    # inputs); xi standardized with the moments of its Gaussian (carried by
    # the model)
    chi_variance = chi_variance_over_xi(
        functional_rhs,
        data["stochastic_parameters_lbfgs"],
        data["feature_parameters_train"],
    )
    logger.info(f"E_s[Var_xi(chi)] = {chi_variance:.3e}")
    loss_weights = normalized_loss_weights(
        getattr(inp, f"loss_weights_{args.method}"), chi_variance
    )

    # Hyperparameters of the best HPO trial, converted as during the HPO
    best_params_file = os.path.join(
        step_path(args.recipe, inp.hpo_path), args.method, "best_params.json"
    )
    with open(best_params_file) as f:
        best_params = json.load(f)["best_params"]
    hyperparameters = sample_hyperparameters(
        optuna.trial.FixedTrial(best_params)
    )
    logger.info(f"Hyperparameters: {hyperparameters}")

    log_folder = os.path.join(
        step_path(args.recipe, inp.models_path), args.method
    )
    # Never mix checkpoints of two runs: remove or rename old runs first
    assert not os.path.exists(
        log_folder
    ), f"{log_folder} exists, remove or rename it before training"
    os.makedirs(log_folder)
    shutil.copy(args.recipe, os.path.join(log_folder, "recipe.yml"))
    run_info = {
        "method": args.method,
        "chi_variance_over_xi": chi_variance,
        "hyperparameters": hyperparameters,
    }
    with open(os.path.join(log_folder, "run.json"), "w") as f:
        json.dump(run_info, f, indent=2)

    # Same order as in an HPO trial: loaders, seed, model, training
    train_data_loader = make_data_loader(
        data["feature_parameters_train"],
        hyperparameters["batch_size_features"],
        shuffle=True,
    )
    test_data_loader = make_data_loader(
        data["feature_parameters_test"],
        hyperparameters["batch_size_features"],
        shuffle=False,
    )
    # Training xi: new draws from the Gaussian at every step
    train_sampler = StochasticParametersSamplerDistribution(
        torch.distributions.Independent(
            torch.distributions.Normal(torch.Tensor(mu), torch.Tensor(sigma)),
            reinterpreted_batch_ndims=1,
        )
    )

    set_seed(inp.seed_train)

    # Unbounded decoder output (same as in hpo.py)
    model = FunctionalParametersEncoder(
        data_dim=mu.shape[0],
        stochastic_mean=torch.Tensor(mu),
        stochastic_std=torch.Tensor(sigma),
        latent_dim=inp.latent_dim,
        hidden_units=hyperparameters["hidden_units"],
        activation_name=inp.activation_name,
        loss_fn=LOSSES[inp.loss],
    )
    model.train_model(
        train_data_loader=train_data_loader,
        # num_epochs is recomputed by train_model from num_steps
        num_epochs=1,
        num_steps=inp.num_steps_adam,
        learning_rate=hyperparameters["learning_rate"],
        learning_rate_end=hyperparameters["learning_rate_end"],
        batch_size_stochastic_parameters=hyperparameters[
            "batch_size_stochastic_parameters"
        ],
        functional_rhs=functional_rhs,
        stochastic_parameters_sampler=train_sampler,
        test_data_loader=test_data_loader,
        log_folder=log_folder,
        log_freq=inp.log_freq,
        save_freq=inp.save_freq,
        enable_mps=inp.enable_mps,
        enable_cuda=inp.enable_cuda,
        loss_weights=loss_weights,
        # Every test batch uses all the test xi: a deterministic test loss
        test_stochastic_parameters=torch.from_numpy(
            data["stochastic_parameters_test"]
        ),
        # LBFGS refinement always runs
        num_steps_lbfgs=inp.num_steps_lbfgs,
        lbfgs_num_data=inp.lbfgs_num_data,
        lbfgs_stochastic_parameters=torch.from_numpy(
            data["stochastic_parameters_lbfgs"]
        ),
    )
    logger.info(f"Best model: {os.path.join(log_folder, 'model_best.pt')}")


if __name__ == "__main__":
    main()
