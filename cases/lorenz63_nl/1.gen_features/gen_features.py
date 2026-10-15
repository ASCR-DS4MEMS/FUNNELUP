import argparse
import os
import shutil

import numpy as np

from cases.common.pipeline import step_path
from cases.common.propagation import run_until_successes
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.simulators.lorenz63 import NonLinear_L63_Simulator


def main():
    parser = argparse.ArgumentParser(description="Full-model solves")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    data_path = step_path(args.recipe, inp.data_path)
    os.makedirs(data_path, exist_ok=True)
    shutil.copy(args.recipe, os.path.join(data_path, "recipe.yml"))

    simulator = NonLinear_L63_Simulator(tmax=inp.t_final)
    stochastic_low = np.array(inp.stochastic_low)
    stochastic_high = np.array(inp.stochastic_high)
    rng = np.random.default_rng(inp.seed_solves)

    def sample_fn():
        return rng.uniform(low=stochastic_low, high=stochastic_high)

    def solve(row):
        states = simulator.simulate(
            w1=row[0], w2=row[1], n_points=inp.n_time_points
        )
        result = {
            "states": states,
            "feature_parameters": simulator.compute_feature_parameters(states),
        }
        return result

    n_successes = (
        inp.max_n_train_solves + inp.max_n_test_solves + inp.n_val_solves
    )
    logger.info(f"Run full-model solves until {n_successes} succeed")
    solves = run_until_successes(solve, sample_fn, n_successes)
    # The time grid is the same for every solve
    solves["times"] = np.linspace(0.0, inp.t_final, inp.n_time_points)

    output_file = os.path.join(data_path, "features.npz")
    np.savez(output_file, **solves)
    logger.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
