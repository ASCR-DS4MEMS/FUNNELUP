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
from demo.common.pipeline import (
    LOSSES,
    draw_rows,
    load_posterior_samples,
    load_training_data,
    recipe_chain,
    run_arguments,
    run_name,
    step_path,
)
from demo.common.sa_channel import AUG_MODES, RE_TAU_ROUND
from demo.common.seeding import set_seed
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.functions.sa import SpalartAllmaras_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from funnelup.model.functional_encoder import FunctionalParametersEncoder


def main():
    args = run_arguments(
        "Train the embedding of one run",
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

    # Hyperparameters of the best HPO trial, converted as during the HPO:
    # from the HPO of this run, or, with hpo_from_sweep, from that of the
    # sweep run at the same d (the variations have no HPO of their own)
    if inp.hpo_from_sweep:
        hpo_name = run_name(inp.sweep_n_feat, True, "none", args.latent_dim)
    else:
        hpo_name = name
    best_params_file = os.path.join(
        step_path(args.recipe, inp.hpo_path), hpo_name, "best_params.json"
    )
    logger.info(f"Hyperparameters from {best_params_file}")
    with open(best_params_file) as f:
        best_params = json.load(f)["best_params"]
    hyperparameters = sample_hyperparameters(
        optuna.trial.FixedTrial(best_params)
    )
    logger.info(f"Hyperparameters: {hyperparameters}")
    logger.info(
        f"\tTrain features: {data['feature_parameters_train'].shape[0]} "
        f"({data['feature_parameters_train_synthetic'].shape[0]} synthetic)"
    )
    logger.info(f"\tTest features: {data['feature_parameters_test'].shape[0]}")

    log_folder = os.path.join(step_path(args.recipe, inp.models_path), name)
    # Never mix checkpoints of two runs: remove or rename old runs first
    assert not os.path.exists(
        log_folder
    ), f"{log_folder} exists, remove or rename it before training"
    os.makedirs(log_folder)
    shutil.copy(args.recipe, os.path.join(log_folder, "recipe.yml"))
    # Moments of p_xi (posterior samples), to standardize xi
    data["stochastic_mean"] = np.mean(posterior_samples, axis=0)
    data["stochastic_std"] = np.std(posterior_samples, axis=0)
    # Training loss normalized by E_s[Var_xi(chi)] (fixed LBFGS xi x recorded
    # training features); xi standardized with the moments of p_xi (carried
    # by the model)
    chi_variance = chi_variance_over_xi(
        SpalartAllmaras_RHS(Re_tau_round=RE_TAU_ROUND),
        data["stochastic_parameters_lbfgs"],
        data["feature_parameters_train_recorded"],
    )
    logger.info(f"E_s[Var_xi(chi)] = {chi_variance:.3e}")
    run_info = {
        "n_feat": args.n_feat,
        "test_solves": args.test_solves,
        "aug": args.aug,
        "latent_dim": args.latent_dim,
        "hpo_run": hpo_name,
        "n_solves_embedding": data["n_solves_embedding"],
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
    # Training xi: new draws from p_xi at every step
    train_sampler = StochasticParametersSamplerArray(posterior_samples)
    functional_rhs = SpalartAllmaras_RHS(Re_tau_round=RE_TAU_ROUND)

    set_seed(inp.seed_train)

    model = FunctionalParametersEncoder(
        data_dim=posterior_samples.shape[1],
        latent_dim=args.latent_dim,
        hidden_units=hyperparameters["hidden_units"],
        activation_name=inp.activation_name,
        loss_fn=LOSSES[inp.loss],
        final_activation_name="bounded",
        # Decoder output range: the prior box of the calibration
        # [0.6, 0.125, -1, 0.001, 1.75] to [1, 0.14, 1, 0.4, 2.5],
        # widened by 10% of its range on each side, except where that crosses
        # a limit of the model: cb2 >= -1 (the diffusion term has a factor
        # 1 + cb2) and cw2 >= 0 (g = r + cw2 (r^6 - r) < 0 for r > 1 if
        # cw2 < 0: fw < 0 turns destruction into production) (same as in
        # hpo.py)
        min_bounds=torch.Tensor([0.56, 0.1235, -1.0, 0.0, 1.675]),
        max_bounds=torch.Tensor([1.04, 0.1415, 1.2, 0.4399, 2.575]),
        stochastic_mean=torch.Tensor(data["stochastic_mean"]),
        stochastic_std=torch.Tensor(data["stochastic_std"]),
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
        loss_weights=normalized_loss_weights(inp.loss_weights, chi_variance),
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
