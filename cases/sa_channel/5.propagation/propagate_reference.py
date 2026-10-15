import argparse
import os
import shutil
from functools import partial

import numpy as np

from cases.common.pipeline import (
    draw_rows,
    load_posterior_samples,
    recipe_chain,
    step_path,
)
from cases.common.propagation import run_ensemble
from cases.common.sa_channel import n_workers_from_slurm, solve_sa_channel
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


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
    posterior_samples = load_posterior_samples(
        recipes["gen_features"], inp_features
    )
    stochastic_parameters = draw_rows(
        posterior_samples, 2 * n_samples, inp.seed_xi_propagation
    )
    # Collapsed input: every sample replaced by the mean xi, a single solve
    # whose QoI is a point mass
    ensembles = {
        "full_A": stochastic_parameters[:n_samples],
        "full_B": stochastic_parameters[n_samples:],
        "collapsed": np.mean(stochastic_parameters, axis=0, keepdims=True),
    }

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

    for name in ensembles:
        logger.info(f"Run {name}: {ensembles[name].shape[0]} solves")
        results = run_ensemble(solve, ensembles[name], n_workers=n_workers)
        output_file = os.path.join(propagation_path, f"{name}.npz")
        np.savez(output_file, **results)
        logger.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
