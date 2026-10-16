import os
import shutil

import numpy as np
import optuna

from demo.common.hpo import make_objective
from demo.common.normalization import (
    chi_variance_over_xi,
    normalized_loss_weights,
)
from demo.common.pipeline import (
    LOSSES,
    draw_rows,
    load_posterior_samples,
    load_training_data,
    queued_params,
    recipe_chain,
    run_arguments,
    run_name,
    step_path,
)
from demo.common.sa_channel import AUG_MODES, RE_TAU_ROUND
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.functions.sa import SpalartAllmaras_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from funnelup.model.hyper_opt import run_study


def main():
    args = run_arguments(
        "Hyperparameter optimization of one run",
        aug_modes=AUG_MODES,
        latent_dim=True,
    )
    inp = ri.basic_input(args.recipe)
    assert (
        inp.loss in LOSSES
    ), f"loss {inp.loss}: only mse (LOSSES in demo/common/pipeline.py)"
    recipes = recipe_chain(args.recipe)
    posterior_samples = load_posterior_samples(
        recipes["gen_features"], recipes["inp_features"]
    )

    def draw_stochastic_parameters(n_samples, seed):
        return draw_rows(posterior_samples, n_samples, seed)

    data = load_training_data(
        args.recipe,
        args.n_feat,
        args.test_solves,
        args.aug,
        draw_stochastic_parameters=draw_stochastic_parameters,
    )
    name = run_name(args.n_feat, args.test_solves, args.aug, args.latent_dim)
    hpo_folder = os.path.join(step_path(args.recipe, inp.hpo_path), name)
    os.makedirs(hpo_folder, exist_ok=True)
    shutil.copy(args.recipe, os.path.join(hpo_folder, "recipe.yml"))

    # Training xi: new draws from p_xi at every step
    train_sampler = StochasticParametersSamplerArray(posterior_samples)
    # Moments of p_xi (posterior samples), to standardize xi
    data["stochastic_mean"] = np.mean(posterior_samples, axis=0)
    data["stochastic_std"] = np.std(posterior_samples, axis=0)
    functional_rhs = SpalartAllmaras_RHS(Re_tau_round=RE_TAU_ROUND)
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
        latent_dim=args.latent_dim,
        # Decoder output range: the prior box of the calibration
        # [0.6, 0.125, -1, 0.001, 1.75] to [1, 0.14, 1, 0.4, 2.5],
        # widened by 10% of its range on each side, except where that crosses
        # a limit of the model: cb2 >= -1 (the diffusion term has a factor
        # 1 + cb2) and cw2 >= 0 (g = r + cw2 (r^6 - r) < 0 for r > 1 if
        # cw2 < 0: fw < 0 turns destruction into production) (same as in
        # train.py)
        min_bounds=np.array([0.56, 0.1235, -1.0, 0.0, 1.675]),
        max_bounds=np.array([1.04, 0.1415, 1.2, 0.4399, 2.575]),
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
    logger.info(f"HPO of {name}: {n_trials_worker} trials")
    run_study(
        objective,
        study_name=name,
        storage_folder=hpo_folder,
        n_trials=n_trials_worker,
        queued_params=queued_params(args.recipe, inp),
        sampler=sampler,
    )


if __name__ == "__main__":
    main()
