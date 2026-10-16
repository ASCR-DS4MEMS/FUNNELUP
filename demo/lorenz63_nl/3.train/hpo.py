import os
import shutil

import numpy as np
import torch

from demo.common.hpo import make_objective
from demo.common.normalization import (
    chi_variance_over_xi,
    normalized_loss_weights,
)
from demo.common.pipeline import (
    LOSSES,
    load_training_data,
    queued_params,
    run_arguments,
    run_name,
    step_path,
)
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.functions.lorenz63 import NonLinearLorenz63_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerDistribution,
)
from funnelup.model.hyper_opt import run_study


def main():
    args = run_arguments("Hyperparameter optimization of one run")
    inp = ri.basic_input(args.recipe)
    assert (
        inp.loss in LOSSES
    ), f"loss {inp.loss}: only mse (LOSSES in demo/common/pipeline.py)"
    data = load_training_data(
        args.recipe, args.n_feat, args.test_solves, args.aug
    )
    name = run_name(args.n_feat, args.test_solves, args.aug)
    hpo_folder = os.path.join(step_path(args.recipe, inp.hpo_path), name)
    os.makedirs(hpo_folder, exist_ok=True)
    shutil.copy(args.recipe, os.path.join(hpo_folder, "recipe.yml"))

    # Training xi: new draws from p_xi at every step
    train_sampler = StochasticParametersSamplerDistribution(
        torch.distributions.Uniform(
            torch.Tensor(data["stochastic_low"]),
            torch.Tensor(data["stochastic_high"]),
        )
    )
    functional_rhs = NonLinearLorenz63_RHS()
    # Training loss normalized by E_s[Var_xi(chi)] (fixed LBFGS xi x recorded
    # training features); xi standardized with the moments of p_xi (carried
    # by the model)
    chi_variance = chi_variance_over_xi(
        functional_rhs,
        data["stochastic_parameters_lbfgs"],
        data["feature_parameters_train_recorded"],
    )
    logger.info(f"E_s[Var_xi(chi)] = {chi_variance:.3e}")
    objective = make_objective(
        train_feature_parameters=data["feature_parameters_train"],
        test_feature_parameters=data["feature_parameters_test"],
        train_sampler=train_sampler,
        test_stochastic_parameters=data["stochastic_parameters_test"],
        lbfgs_stochastic_parameters=data["stochastic_parameters_lbfgs"],
        functional_rhs=functional_rhs,
        loss_fn=LOSSES[inp.loss],
        loss_weights=normalized_loss_weights(inp.loss_weights, chi_variance),
        latent_dim=inp.latent_dim,
        # Decoder output range: the support of p_xi, [0, 0.25] for each
        # parameter, widened by 10% of its range on each side (same as in
        # train.py)
        min_bounds=np.array([-0.025, -0.025]),
        max_bounds=np.array([0.275, 0.275]),
        stochastic_mean=data["stochastic_mean"],
        stochastic_std=data["stochastic_std"],
        num_steps_adam=inp.num_steps_adam,
        num_steps_lbfgs=inp.num_steps_lbfgs,
        lbfgs_num_data=inp.lbfgs_num_data,
        log_root=hpo_folder,
        seed=inp.seed_train,
        enable_mps=inp.enable_mps,
        enable_cuda=inp.enable_cuda,
        activation_name=inp.activation_name,
    )
    # Resumable: the sqlite study is reloaded if it exists
    logger.info(f"HPO of {name}: {inp.n_trials} trials")
    run_study(
        objective,
        study_name=name,
        storage_folder=hpo_folder,
        n_trials=inp.n_trials,
        queued_params=queued_params(args.recipe, inp),
    )


if __name__ == "__main__":
    main()
