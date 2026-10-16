import json
import os
import shutil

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
    load_training_data,
    run_arguments,
    run_name,
    step_path,
)
from demo.common.seeding import set_seed
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.functions.lorenz63 import NonLinearLorenz63_RHS
from funnelup.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerDistribution,
)
from funnelup.model.functional_encoder import FunctionalParametersEncoder


def main():
    args = run_arguments("Train the embedding of one run")
    inp = ri.basic_input(args.recipe)
    assert (
        inp.loss in LOSSES
    ), f"loss {inp.loss}: only mse (LOSSES in demo/common/pipeline.py)"
    data = load_training_data(
        args.recipe, args.n_feat, args.test_solves, args.aug
    )
    name = run_name(args.n_feat, args.test_solves, args.aug)

    # Hyperparameters of the best HPO trial, converted as during the HPO
    best_params_file = os.path.join(
        step_path(args.recipe, inp.hpo_path), name, "best_params.json"
    )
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
    # Training loss normalized by E_s[Var_xi(chi)] (fixed LBFGS xi x recorded
    # training features); xi standardized with the moments of p_xi (carried
    # by the model)
    chi_variance = chi_variance_over_xi(
        NonLinearLorenz63_RHS(),
        data["stochastic_parameters_lbfgs"],
        data["feature_parameters_train_recorded"],
    )
    logger.info(f"E_s[Var_xi(chi)] = {chi_variance:.3e}")
    run_info = {
        "n_feat": args.n_feat,
        "test_solves": args.test_solves,
        "aug": args.aug,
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
    train_sampler = StochasticParametersSamplerDistribution(
        torch.distributions.Uniform(
            torch.Tensor(data["stochastic_low"]),
            torch.Tensor(data["stochastic_high"]),
        )
    )
    functional_rhs = NonLinearLorenz63_RHS()

    set_seed(inp.seed_train)

    model = FunctionalParametersEncoder(
        data_dim=data["stochastic_low"].shape[0],
        latent_dim=inp.latent_dim,
        hidden_units=hyperparameters["hidden_units"],
        activation_name=inp.activation_name,
        loss_fn=LOSSES[inp.loss],
        final_activation_name="bounded",
        # Decoder output range: the support of p_xi, [0, 0.25] for each
        # parameter, widened by 10% of its range on each side (same as in
        # hpo.py)
        min_bounds=torch.Tensor([-0.025, -0.025]),
        max_bounds=torch.Tensor([0.275, 0.275]),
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
