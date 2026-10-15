import os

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
from cases.common.qoi import qoi_lorenz63
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.simulators.lorenz63 import NonLinear_L63_Simulator


def main():
    args = run_arguments("Embedded-model ensemble of one run")
    inp = ri.basic_input(args.recipe)
    train_recipe = step_path(args.recipe, inp.train_recipe)
    recipes = recipe_chain(train_recipe)
    name = run_name(args.n_feat, args.test_solves, args.aug)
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

    inp_features = recipes["inp_features"]
    simulator = NonLinear_L63_Simulator(tmax=inp_features.t_final)
    times = np.linspace(0.0, inp_features.t_final, inp_features.n_time_points)

    def solve(row):
        states = simulator.simulate(
            w1=row[0], w2=row[1], n_points=inp_features.n_time_points
        )
        result = {
            "states": states,
            "feature_parameters": simulator.compute_feature_parameters(states),
        }
        qoi = qoi_lorenz63(times, states, inp.taus)
        for key in qoi:
            result[key] = qoi[key]
        return result

    logger.info(f"Run embedded {name}: {reconstructed.shape[0]} solves")
    results = run_ensemble(solve, reconstructed)
    output_file = os.path.join(propagation_path, f"embedded_{name}.npz")
    np.savez(output_file, xi_original=stochastic_parameters, **results)
    logger.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
