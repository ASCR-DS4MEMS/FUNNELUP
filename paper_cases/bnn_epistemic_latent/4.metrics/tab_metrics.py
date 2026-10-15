import argparse
import json
import os

import numpy as np

from paper_cases.bnn_common.metrics import relative_moment_errors
from paper_cases.bnn_common.training import run_name
from demo.common.pipeline import step_path
from demo.common.tables import single_cell, write_tables
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri

ERRORS = ["mse_mean", "mse_std", "w1"]
RELATIVE_ERRORS = ["rel_mean", "rel_std"]


def main():
    parser = argparse.ArgumentParser(description="Metrics table")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    metrics_path = step_path(args.recipe, inp.metrics_path)

    # csv: absolute and relative errors; LaTeX: relative errors (%) of the
    # mean and std of chi over xi (100 MSE / mean of the reference^2, over
    # the same inputs), and W1
    header = ["method", "L", "L_inf"] + ERRORS + RELATIVE_ERRORS
    tex_columns = ["method", "L", "L_inf"] + RELATIVE_ERRORS + ["w1"]
    tex_header = [
        "Method",
        r"$\mathcal{L}$",
        r"$\mathcal{L}_{\infty}$",
        r"Rel. error of $E_\xi[\chi]$ (\%)",
        r"Rel. error of $\sigma_\xi[\chi]$ (\%)",
        r"$W_1$",
    ]
    rows = []
    floor_row = None
    # One row per run: each method at each embedding dimension
    runs = [run_name(m, d) for m in inp.methods for d in inp.latent_dims]
    for run in runs:
        metrics_file = os.path.join(metrics_path, f"{run}.json")
        if not os.path.exists(metrics_file):
            logger.warning(f"\t{metrics_file} not found, reported as n/a")
            rows.append([run] + ["n/a"] * (len(header) - 1))
            continue
        with open(metrics_file) as f:
            metrics = json.load(f)
        moments = np.load(os.path.join(metrics_path, f"{run}_moments.npz"))
        errors = {}
        for side in ["embedded", "noise_floor"]:
            errors[side] = dict(metrics["errors"][side])
            errors[side].update(
                relative_moment_errors(
                    errors[side], moments, inp.n_inputs_predictive
                )
            )
        row = [run]
        for key in ["L", "L_inf"]:
            row.append(single_cell(metrics["chi_val"][key]))
        for key in ERRORS + RELATIVE_ERRORS:
            row.append(single_cell(errors["embedded"][key]))
        rows.append(row)
        # The noise floor (A vs B) is the same for every run
        if floor_row is None:
            floor_row = ["Noise floor", "", ""]
            for key in ERRORS + RELATIVE_ERRORS:
                floor_row.append(single_cell(errors["noise_floor"][key]))
    assert floor_row is not None, f"no metrics found in {metrics_path}"
    rows = [floor_row] + rows
    stem = os.path.join(metrics_path, "metrics")
    tex_rows = [
        [row[header.index(column)] for column in tex_columns] for row in rows
    ]
    write_tables(header, header, rows, f"{stem}.csv", os.devnull)
    write_tables(tex_columns, tex_header, tex_rows, os.devnull, f"{stem}.tex")
    logger.info(f"Saved {stem}.csv and {stem}.tex")


if __name__ == "__main__":
    main()
