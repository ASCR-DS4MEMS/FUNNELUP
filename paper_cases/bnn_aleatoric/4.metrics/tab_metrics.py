import argparse
import json
import os

import numpy as np

from demo.common.pipeline import step_path
from demo.common.tables import single_cell, write_tables
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from paper_cases.bnn_common.figures import METHOD_LABELS
from paper_cases.bnn_common.metrics import relative_moment_errors

ERRORS = ["mse_mean", "mse_std", "w1"]
RELATIVE_ERRORS = ["rel_mean", "rel_std"]


def main():
    parser = argparse.ArgumentParser(description="Metrics table")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    metrics_path = step_path(args.recipe, inp.metrics_path)

    # csv: L, L_inf, absolute and relative errors; LaTeX (paper): relative
    # errors (%) of the mean and std of chi over xi (100 MSE / mean of the
    # reference^2, over the same inputs) and W1, methods named and ordered
    # as in the paper (METHOD_LABELS)
    header = ["method", "L", "L_inf"] + ERRORS + RELATIVE_ERRORS
    tex_columns = ["method"] + RELATIVE_ERRORS + ["w1"]
    tex_header = [
        "Method",
        r"Rel. MSE of $E_\xi[\chi]$ (\%)",
        r"Rel. MSE of $\sigma_\xi[\chi]$ (\%)",
        r"$W_1$",
    ]
    rows = []
    floor_row = None
    for method in inp.methods:
        metrics_file = os.path.join(metrics_path, f"{method}.json")
        if not os.path.exists(metrics_file):
            logger.warning(f"\t{metrics_file} not found, reported as n/a")
            rows.append([method] + ["n/a"] * (len(header) - 1))
            continue
        with open(metrics_file) as f:
            metrics = json.load(f)
        moments = np.load(os.path.join(metrics_path, f"{method}_moments.npz"))
        errors = {}
        for side in ["embedded", "noise_floor"]:
            errors[side] = dict(metrics["errors"][side])
            errors[side].update(
                relative_moment_errors(
                    errors[side], moments, inp.n_inputs_predictive
                )
            )
        row = [method]
        for key in ["L", "L_inf"]:
            row.append(single_cell(metrics["chi_val"][key]))
        for key in ERRORS + RELATIVE_ERRORS:
            row.append(single_cell(errors["embedded"][key]))
        rows.append(row)
        # The noise floor (A vs B) is the same for every method
        if floor_row is None:
            floor_row = ["Noise floor", "", ""]
            for key in ERRORS + RELATIVE_ERRORS:
                floor_row.append(single_cell(errors["noise_floor"][key]))
    assert floor_row is not None, f"no metrics found in {metrics_path}"
    rows = [floor_row] + rows
    stem = os.path.join(metrics_path, "metrics")
    tex_order = ["Noise floor"] + [
        method for method in METHOD_LABELS if method in inp.methods
    ]
    tex_rows = []
    for name in tex_order:
        row = rows[[r[0] for r in rows].index(name)]
        tex_row = [row[header.index(column)] for column in tex_columns]
        tex_row[0] = METHOD_LABELS.get(name, name)
        tex_rows.append(tex_row)
    write_tables(header, header, rows, f"{stem}.csv", os.devnull)
    write_tables(tex_columns, tex_header, tex_rows, os.devnull, f"{stem}.tex")
    logger.info(f"Saved {stem}.csv and {stem}.tex")


if __name__ == "__main__":
    main()
