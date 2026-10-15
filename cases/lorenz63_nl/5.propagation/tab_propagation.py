import argparse
import json
import os

from cases.common.pipeline import (
    n_solves_embedding,
    recipe_chain,
    run_name,
    step_path,
)
from cases.common.qoi import qoi_names_lorenz63
from cases.common.tables import single_cell, write_tables
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def load_metrics(metrics_path: str, name: str) -> dict | None:
    """Propagation metrics of a run, None if the run has no metrics."""
    metrics_file = os.path.join(metrics_path, f"{name}.json")
    if not os.path.exists(metrics_file):
        logger.warning(f"\t{metrics_file} not found, reported as n/a")
        metrics = None
    else:
        with open(metrics_file) as f:
            metrics = json.load(f)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Propagation tables")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    recipes = recipe_chain(step_path(args.recipe, inp.train_recipe))
    metrics_path = step_path(args.recipe, inp.metrics_path)

    # One column per QoI (x, y, z at each tau): the embedding W1 as a
    # percentage of the collapsed-input W1, the noise floor being 0
    header = ["n_feat"]
    tex_header = [r"$N_{\rm feat}$"]
    for qoi_name in qoi_names_lorenz63(inp.taus):
        header.append(f"fraction_w1_{qoi_name}_percent")
        tex_header.append(f"$\\overline{{w_{{1,{qoi_name}}}}}$ (\\%)")

    # One table per (test_solves, aug) pair, one row per n_feat
    for test_solves in [True, False]:
        for aug in [False, True]:
            rows = []
            for n_feat in recipes["inp_split"].n_feat_list:
                metrics = load_metrics(
                    metrics_path, run_name(n_feat, test_solves, aug)
                )
                # N_feat counts every solve used, test solves included
                row = [str(n_solves_embedding(n_feat, test_solves))]
                for i_qoi in range(len(header) - 1):
                    if metrics is None:
                        fraction = None
                    else:
                        fraction = (
                            100.0
                            * metrics["w1_fraction_of_collapsed_error"][i_qoi]
                        )
                    row.append(single_cell(fraction, number_format=".2f"))
                rows.append(row)
            stem = os.path.join(
                metrics_path,
                f"propagation_test_solves_{str(test_solves).lower()}"
                f"_aug_{str(aug).lower()}",
            )
            write_tables(
                header, tex_header, rows, f"{stem}.csv", f"{stem}.tex"
            )
            logger.info(f"Saved {stem}.csv and {stem}.tex")


if __name__ == "__main__":
    main()
