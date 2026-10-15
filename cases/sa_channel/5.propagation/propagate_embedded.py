import os
from functools import partial

import numpy as np
import torch

from cases.common.pipeline import (
    load_embedding,
    model_folder,
    recipe_chain,
    run_arguments,
    run_name,
    step_path,
)
from cases.common.propagation import run_ensemble
from cases.common.sa_channel import (
    AUG_MODES,
    n_workers_from_slurm,
    solve_sa_channel,
)
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def main():
    args = run_arguments(
        "Embedded-model ensemble of one run",
        aug_modes=AUG_MODES,
        latent_dim=True,
    )
    inp = ri.basic_input(args.recipe)
    train_recipe = step_path(args.recipe, inp.train_recipe)
    recipes = recipe_chain(train_recipe)
    inp_features = recipes["inp_features"]
    name = run_name(args.n_feat, args.test_solves, args.aug, args.latent_dim)
    propagation_path = step_path(args.recipe, inp.propagation_path)

    # xi'' = g_dagger(g(xi)) on the ensemble A; it is compared with the full
    # model on the independent ensemble B
    full_A = np.load(os.path.join(propagation_path, "full_A.npz"))
    stochastic_parameters = full_A["stochastic_parameters"]
    model = load_embedding(
        model_folder(train_recipe, name), recipes["inp_train"].loss
    )
    with torch.no_grad():
        reconstructed = model(torch.Tensor(stochastic_parameters))
    reconstructed = reconstructed.cpu().numpy().astype(np.float64)

    # A partial of a module-level function, so that it can be sent to the
    # parallel processes
    solve = partial(
        solve_sa_channel,
        steps=inp_features.steps,
        dt=inp_features.dt,
        residual_tolerance=inp_features.residual_tolerance,
        n_feature_points=inp_features.n_feature_points,
        y_plus_targets=inp.y_plus_targets,
    )
    n_workers = n_workers_from_slurm()

    logger.info(f"Run embedded {name}: {reconstructed.shape[0]} solves")
    results = run_ensemble(solve, reconstructed, n_workers=n_workers)
    output_file = os.path.join(propagation_path, f"embedded_{name}.npz")
    np.savez(output_file, xi_original=stochastic_parameters, **results)
    logger.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
