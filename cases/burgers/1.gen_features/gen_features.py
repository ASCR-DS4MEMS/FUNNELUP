import os
import shutil
import sys

import numpy as np

from gonue import logger
from gonue.basicutilityc import ReadInput as ri
from gonue.simulators.burgers import (
    Linear_Burgers_Simulator,
    NonLinear_Burgers_Simulator,
)


def make_simulator(closure: str):
    if closure == "linear":
        simulator = Linear_Burgers_Simulator()
    elif closure == "nonlinear":
        simulator = NonLinear_Burgers_Simulator()
    else:
        raise ValueError(f"Unknown closure {closure}")
    return simulator


def run_solves(simulator, stochastic_parameters: np.ndarray) -> dict:
    """Run one full-model solve per stochastic_parameters sample

    Parameters
    ----------
    simulator : Base_Burgers_Simulator
        Burgers simulator.
    stochastic_parameters : np.ndarray
        Inputs (w1, w2), shape (n_solves, 2).

    Returns
    -------
    solves : dict
        ``x`` (nx,), ``u`` (n_solves, nx), ``feature_parameters``
        (n_solves, nx - 1) holding du/dx at the cell faces, and ``success``
        (n_solves,). Failed solves are NaN.
    """
    n_solves = stochastic_parameters.shape[0]
    dx = simulator.L / (simulator.nx - 1)
    u = np.full((n_solves, simulator.nx), np.nan)
    feature_parameters = np.full((n_solves, simulator.nx - 1), np.nan)
    success = np.zeros(n_solves, dtype=bool)
    x = None
    for i_solve in range(n_solves):
        w1 = stochastic_parameters[i_solve, 0]
        w2 = stochastic_parameters[i_solve, 1]
        try:
            x, u_solve = simulator.simulate(w1=w1, w2=w2)
        except RuntimeError as err:
            # Deterministic solver: record the failure, never retry
            logger.warning(f"\tSolve {i_solve} failed ({w1=}, {w2=}): {err}")
            continue
        u[i_solve] = u_solve
        feature_parameters[i_solve] = (u_solve[1:] - u_solve[:-1]) / dx
        success[i_solve] = True
    logger.info(f"\t{np.sum(success)} / {n_solves} solves succeeded")
    assert x is not None, "all solves failed"
    solves = {
        "x": x,
        "u": u,
        "feature_parameters": feature_parameters,
        "success": success,
    }
    return solves


def main():
    inp = ri.basic_input(sys.argv[1])
    os.makedirs(inp.data_path, exist_ok=True)
    shutil.copy(sys.argv[1], os.path.join(inp.data_path, "recipe.yml"))

    simulator = make_simulator(inp.closure)
    stochastic_low = np.array(inp.stochastic_low)
    stochastic_high = np.array(inp.stochastic_high)

    outputs = {"dx": simulator.L / (simulator.nx - 1)}
    for split_name in ["train", "test", "val"]:
        if split_name == "train":
            n_solves = inp.n_train_solves
            seed = inp.seed_train_solves
        elif split_name == "test":
            n_solves = inp.n_test_solves
            seed = inp.seed_test_solves
        else:
            n_solves = inp.n_val_solves
            seed = inp.seed_val_solves
        if n_solves == 0:
            logger.info(f"No {split_name} solves requested, skip")
            continue
        logger.info(f"Run {n_solves} {split_name} solves")
        rng = np.random.default_rng(seed)
        stochastic_parameters = rng.uniform(
            low=stochastic_low,
            high=stochastic_high,
            size=(n_solves, stochastic_low.shape[0]),
        )
        solves = run_solves(simulator, stochastic_parameters)
        outputs[f"stochastic_parameters_{split_name}_solves"] = (
            stochastic_parameters
        )
        outputs["x"] = solves["x"]
        for key in ["u", "feature_parameters", "success"]:
            outputs[f"{key}_{split_name}_solves"] = solves[key]

    output_file = os.path.join(inp.data_path, "features.npz")
    np.savez(output_file, **outputs)
    logger.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
