import argparse
import json
import os

from cases.common.pipeline import step_path
from cases.common.tables import single_cell, write_tables
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri

ERRORS = ["mse_mean", "mse_std", "w1"]


def main():
    parser = argparse.ArgumentParser(description="Metrics table")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    metrics_path = step_path(args.recipe, inp.metrics_path)

    header = ["method", "L", "L_inf"] + ERRORS
    tex_header = [
        "Method",
        r"$\mathcal{L}$",
        r"$\mathcal{L}_{\infty}$",
        r"MSE of $E_\xi[\chi]$",
        r"MSE of $\sigma_\xi[\chi]$",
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
        row = [method]
        for key in ["L", "L_inf"]:
            row.append(single_cell(metrics["chi_val"][key]))
        for key in ERRORS:
            row.append(single_cell(metrics["errors"]["embedded"][key]))
        rows.append(row)
        # The noise floor (A vs B) is the same for every method
        if floor_row is None:
            floor_row = ["noise_floor", "", ""]
            for key in ERRORS:
                floor_row.append(
                    single_cell(metrics["errors"]["noise_floor"][key])
                )
    assert floor_row is not None, f"no metrics found in {metrics_path}"
    stem = os.path.join(metrics_path, "metrics")
    write_tables(
        header, tex_header, [floor_row] + rows, f"{stem}.csv", f"{stem}.tex"
    )
    logger.info(f"Saved {stem}.csv and {stem}.tex")


if __name__ == "__main__":
    main()
