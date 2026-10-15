import argparse
import json
import os

from cases.common.pipeline import (
    n_solves_embedding,
    recipe_chain,
    run_name,
    step_path,
)
from cases.common.tables import single_cell, write_tables
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def read_metric(metrics_path: str, name: str, group: str, key: str):
    """One validation metric of a run, None if the run has no metrics."""
    metrics_file = os.path.join(metrics_path, f"{name}.json")
    if not os.path.exists(metrics_file):
        logger.warning(f"\t{metrics_file} not found, reported as n/a")
        value = None
    else:
        with open(metrics_file) as f:
            value = json.load(f)[group][key]
    return value


def main():
    parser = argparse.ArgumentParser(description="Validation-loss table")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    recipes = recipe_chain(step_path(args.recipe, inp.train_recipe))
    metrics_path = step_path(args.recipe, inp.metrics_path)

    columns = [("chi_val", "L"), ("chi_val", "L_inf")]
    header = ["n_feat", "L", "L_inf"]
    tex_header = [
        r"$N_{\rm feat}$",
        r"$\mathcal{L}$",
        r"$\mathcal{L}_{\infty}$",
    ]
    # One table per (test_solves, aug) pair, one row per n_feat
    for test_solves in [True, False]:
        for aug in [False, True]:
            rows = []
            for n_feat in recipes["inp_split"].n_feat_list:
                name = run_name(n_feat, test_solves, aug)
                # N_feat counts every solve used, test solves included
                row = [str(n_solves_embedding(n_feat, test_solves))]
                for group, key in columns:
                    value = read_metric(metrics_path, name, group, key)
                    row.append(single_cell(value))
                rows.append(row)
            stem = os.path.join(
                metrics_path,
                f"val_loss_test_solves_{str(test_solves).lower()}"
                f"_aug_{str(aug).lower()}",
            )
            write_tables(
                header, tex_header, rows, f"{stem}.csv", f"{stem}.tex"
            )
            logger.info(f"Saved {stem}.csv and {stem}.tex")


if __name__ == "__main__":
    main()
