import argparse
import os
import shutil

import numpy as np

from cases.common.pipeline import draw_uniform, recipe_chain, step_path
from cases.common.propagation import run_ensemble
from cases.common.qoi import qoi_lorenz63
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.simulators.lorenz63 import NonLinear_L63_Simulator


def main():
    parser = argparse.ArgumentParser(
        description="Full-model ensembles A and B, and collapsed input"
    )
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    recipes = recipe_chain(step_path(args.recipe, inp.train_recipe))
    inp_features = recipes["inp_features"]
    propagation_path = step_path(args.recipe, inp.propagation_path)
    os.makedirs(propagation_path, exist_ok=True)
    shutil.copy(args.recipe, os.path.join(propagation_path, "recipe.yml"))

    n_samples = inp.n_propagation_samples
    stochastic_parameters = draw_uniform(
        np.array(inp_features.stochastic_low),
        np.array(inp_features.stochastic_high),
        2 * n_samples,
        inp.seed_xi_propagation,
    )
    # Collapsed input: every sample replaced by the mean xi, a single solve
    # whose QoI is a point mass
    ensembles = {
        "full_A": stochastic_parameters[:n_samples],
        "full_B": stochastic_parameters[n_samples:],
        "collapsed": np.mean(stochastic_parameters, axis=0, keepdims=True),
    }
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

    for name in ensembles:
        logger.info(f"Run {name}: {ensembles[name].shape[0]} solves")
        results = run_ensemble(solve, ensembles[name])
        output_file = os.path.join(propagation_path, f"{name}.npz")
        np.savez(output_file, **results)
        logger.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
