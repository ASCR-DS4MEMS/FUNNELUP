import os
import shutil
import sys

import numpy as np
import torch

from cases.common.seeding import set_seed
from gonue import logger
from gonue.basicutilityc import ReadInput as ri
from gonue.functions.burgers import LinearBurgers_RHS, NonLinearBurgers_RHS
from gonue.functions.stochastic_parameters_sampler import (
    StochasticParametersSamplerArray,
)
from gonue.model.functional_encoder import FunctionalParametersEncoder
from gonue.model.loss import moment_match_loss, mse_loss, wass_loss

LOSSES = {
    "mse": mse_loss,
    "moment_match": moment_match_loss,
    "wass": wass_loss,
}


def make_functional_rhs(closure: str):
    if closure == "linear":
        functional_rhs = LinearBurgers_RHS()
    elif closure == "nonlinear":
        functional_rhs = NonLinearBurgers_RHS()
    else:
        raise ValueError(f"Unknown closure {closure}")
    return functional_rhs


def make_data_loader(
    feature_parameters: np.ndarray, batch_size: int, shuffle: bool
) -> torch.utils.data.DataLoader:
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(feature_parameters).float()
    )
    # Training drops the last incomplete batch; testing keeps every point
    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle
    )
    return data_loader


def main():
    inp = ri.basic_input(sys.argv[1])
    inp_features = ri.basic_input(inp.gen_features_recipe)
    assert inp.loss in LOSSES, f"Unknown loss {inp.loss}"

    # Paths of the features step are relative to its own step directory
    features_dir = os.path.dirname(os.path.dirname(inp.gen_features_recipe))
    split_file = os.path.join(
        features_dir,
        inp_features.data_path,
        f"split_N{inp_features.n_feat}.npz",
    )
    logger.info(f"Load {split_file}")
    split = np.load(split_file)

    # Synthetic features (if any) are appended to the recorded ones
    feature_parameters_train = np.concatenate(
        (
            split["feature_parameters_train"],
            split["feature_parameters_train_synthetic"],
        ),
        axis=0,
    )
    logger.info(
        f"\tTrain features: {feature_parameters_train.shape[0]} "
        f"({split['feature_parameters_train_synthetic'].shape[0]} synthetic)"
    )
    logger.info(
        f"\tTest features: {split['feature_parameters_test'].shape[0]}"
    )
    train_data_loader = make_data_loader(
        feature_parameters_train, inp.batch_size_features, shuffle=True
    )
    test_data_loader = make_data_loader(
        split["feature_parameters_test"],
        inp.batch_size_features,
        shuffle=False,
    )
    train_sampler = StochasticParametersSamplerArray(split["xi_train"])
    test_sampler = StochasticParametersSamplerArray(split["xi_test"])

    log_folder = os.path.join(inp.models_path, f"N{inp_features.n_feat}")
    # Never mix checkpoints of two runs: remove or rename old runs first
    assert not os.path.exists(
        log_folder
    ), f"{log_folder} exists, remove or rename it before training"
    os.makedirs(log_folder)
    shutil.copy(sys.argv[1], os.path.join(log_folder, "recipe.yml"))

    set_seed(inp.seed_train)
    model = FunctionalParametersEncoder(
        data_dim=split["xi_train"].shape[1],
        latent_dim=inp.latent_dim,
        hidden_units=inp.hidden_units,
        activation_name=inp.activation_name,
        loss_fn=LOSSES[inp.loss],
        final_activation_name="bounded",
        min_bounds=torch.Tensor(np.array(inp_features.stochastic_low)),
        max_bounds=torch.Tensor(np.array(inp_features.stochastic_high)),
    )
    model.train_model(
        train_data_loader=train_data_loader,
        num_epochs=inp.num_epochs,
        learning_rate=inp.learning_rate,
        batch_size_stochastic_parameters=inp.batch_size_stochastic_parameters,
        functional_rhs=make_functional_rhs(inp_features.closure),
        stochastic_parameters_sampler=train_sampler,
        test_data_loader=test_data_loader,
        log_folder=log_folder,
        log_freq=inp.log_freq,
        save_freq=inp.save_freq,
        enable_mps=inp.enable_mps,
        enable_cuda=inp.enable_cuda,
        loss_weights=inp.loss_weights,
        test_stochastic_parameters_sampler=test_sampler,
        # LBFGS refinement always runs, with as many steps as epochs
        num_steps_lbfgs=inp.num_epochs,
        lbfgs_num_data=inp.lbfgs_num_data,
    )
    logger.info(f"Best model: {os.path.join(log_folder, 'model_best.pt')}")


if __name__ == "__main__":
    main()
