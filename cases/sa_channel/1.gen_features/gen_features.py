import argparse
import os
import shutil
from functools import partial

import numpy as np

from cases.common.pipeline import load_posterior_samples, step_path
from cases.common.propagation import run_until_successes
from cases.common.sa_channel import n_workers_from_slurm, solve_sa_channel
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def main():
    parser = argparse.ArgumentParser(description="Full-model solves")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    data_path = step_path(args.recipe, inp.data_path)
    os.makedirs(data_path, exist_ok=True)
    shutil.copy(args.recipe, os.path.join(data_path, "recipe.yml"))

    posterior_samples = load_posterior_samples(args.recipe, inp)
    rng = np.random.default_rng(inp.seed_solves)

    def sample_fn():
        return posterior_samples[rng.integers(0, posterior_samples.shape[0])]

    # A partial of a module-level function, so that it can be sent to the
    # parallel processes
    solve = partial(
        solve_sa_channel,
        steps=inp.steps,
        dt=inp.dt,
        residual_tolerance=inp.residual_tolerance,
        n_feature_points=inp.n_feature_points,
        transient=True,
    )

    n_successes = (
        inp.max_n_train_solves + inp.max_n_test_solves + inp.n_val_solves
    )
    logger.info(f"Run full-model solves until {n_successes} succeed")
    solves = run_until_successes(
        solve, sample_fn, n_successes, n_workers=n_workers_from_slurm()
    )
    # The grid is the same for every solve
    solves["y_plus"] = solves["y_plus"][0]

    output_file = os.path.join(data_path, "features.npz")
    np.savez(output_file, **solves)
    logger.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
