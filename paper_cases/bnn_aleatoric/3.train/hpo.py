import os
import shutil

import numpy as np
import optuna
import torch

from demo.common.hpo import make_objective
from demo.common.normalization import (
    chi_variance_over_xi,
    normalized_loss_weights,
)
from demo.common.pipeline import LOSSES, step_path
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.functions.bnn_chi_ale import BNN_CHI_ALE
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerDistribution,
)
from funnelup.model.hyper_opt import run_study
from paper_cases.bnn_common.data import posterior_stochastic_parameter_file
from paper_cases.bnn_common.training import (
    load_training_data,
    method_arguments,
)

LEARNED_METHODS = ["mse"]


def main():
    args = method_arguments(
        "Hyperparameter optimization of one method", LEARNED_METHODS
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
    hpo_folder = os.path.join(
        step_path(args.recipe, inp.hpo_path), args.method
    )
    os.makedirs(hpo_folder, exist_ok=True)
    shutil.copy(args.recipe, os.path.join(hpo_folder, "recipe.yml"))

    # Training xi: new draws from the Gaussian at every step
    train_sampler = StochasticParametersSamplerDistribution(
        torch.distributions.Independent(
            torch.distributions.Normal(torch.Tensor(mu), torch.Tensor(sigma)),
            reinterpreted_batch_ndims=1,
        )
    )
    objective = make_objective(
        train_feature_parameters=data["feature_parameters_train"],
        test_feature_parameters=data["feature_parameters_test"],
        train_sampler=train_sampler,
        test_stochastic_parameters=data["stochastic_parameters_test"],
        lbfgs_stochastic_parameters=data["stochastic_parameters_lbfgs"],
        functional_rhs=functional_rhs,
        loss_fn=LOSSES[inp.loss],
        loss_weights=normalized_loss_weights(
            getattr(inp, f"loss_weights_{args.method}"), chi_variance
        ),
        latent_dim=inp.latent_dim,
        # Unbounded decoder output (same as in train.py)
        min_bounds=None,
        max_bounds=None,
        data_dim=mu.shape[0],
        stochastic_mean=mu,
        stochastic_std=sigma,
        num_steps_adam=inp.num_steps_adam,
        num_steps_lbfgs=inp.num_steps_lbfgs,
        lbfgs_num_data=inp.lbfgs_num_data,
        log_root=hpo_folder,
        seed=inp.seed_train,
        enable_mps=inp.enable_mps,
        enable_cuda=inp.enable_cuda,
        activation_name=inp.activation_name,
    )
    # This process is one of n_hpo_workers sharing the study (started
    # together by demo/common/hpo_parallel.sh); each runs its share of the
    # trials, and constant_liar keeps concurrent trials apart
    assert (
        inp.n_trials % inp.n_hpo_workers == 0
    ), "n_trials must be a multiple of n_hpo_workers"
    n_trials_worker = inp.n_trials // inp.n_hpo_workers
    if inp.n_hpo_workers > 1:
        sampler = optuna.samplers.TPESampler(constant_liar=True)
    else:
        sampler = None
    # Resumable: the sqlite study is reloaded if it exists
    logger.info(f"HPO of {args.method}: {n_trials_worker} trials")
    run_study(
        objective,
        study_name=args.method,
        storage_folder=hpo_folder,
        n_trials=n_trials_worker,
        sampler=sampler,
    )


if __name__ == "__main__":
    main()
