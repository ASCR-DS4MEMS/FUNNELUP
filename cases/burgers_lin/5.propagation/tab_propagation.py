import argparse
import json
import os

from cases.common.pipeline import (
    n_solves_embedding,
    recipe_chain,
    run_name,
    step_path,
)
from cases.common.qoi import QOI_NAMES_BURGERS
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
    parser = argparse.ArgumentParser(description="Propagation table")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    recipes = recipe_chain(step_path(args.recipe, inp.train_recipe))
    metrics_path = step_path(args.recipe, inp.metrics_path)

    # LaTeX label of each QoI in the column names
    tex_labels = {"max_slope": r"\rm slope", "shock_width": r"\rm width"}
    header = ["n_feat"]
    tex_header = [r"$N_{\rm feat}$"]
    for qoi_name in QOI_NAMES_BURGERS:
        header.append(f"w1_{qoi_name}")
        header.append(f"fraction_w1_{qoi_name}_percent")
        tex_header.append(f"$W_{{1,{tex_labels[qoi_name]}}}$")
        tex_header.append(
            f"$\\overline{{W_{{1,{tex_labels[qoi_name]}}}}}$ (\\%)"
        )

    # The noise floor and the collapsed input do not depend on the run:
    # read them from the first run with metrics
    first_metrics = None
    for n_feat in recipes["inp_split"].n_feat_list:
        for test_solves in [True, False]:
            for aug in [False, True]:
                metrics = load_metrics(
                    metrics_path, run_name(n_feat, test_solves, aug)
                )
                if first_metrics is None and metrics is not None:
                    first_metrics = metrics
    assert first_metrics is not None, f"no metrics found in {metrics_path}"

    # Fraction of the collapsed-input W1, in percent: 0 for the floor, 100
    # for the collapsed input, by definition
    reference_rows = []
    for reference_name, reference_label, fraction in [
        ("noise_floor", "Noise floor", "0.00"),
        ("collapsed", "Collapsed input", "100.00"),
    ]:
        reference_row = [reference_label]
        for i_qoi in range(len(QOI_NAMES_BURGERS)):
            w1 = first_metrics["errors"][reference_name]["w1"][i_qoi]
            reference_row.append(f"{w1:.3g}")
            reference_row.append(fraction)
        reference_rows.append(reference_row)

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
                for i_qoi in range(len(QOI_NAMES_BURGERS)):
                    if metrics is None:
                        w1 = None
                        fraction = None
                    else:
                        w1 = metrics["errors"]["embedded"]["w1"][i_qoi]
                        fraction = (
                            100.0
                            * metrics["w1_fraction_of_collapsed_error"][i_qoi]
                        )
                    row.append(single_cell(w1))
                    row.append(single_cell(fraction, number_format=".2f"))
                rows.append(row)
            stem = os.path.join(
                metrics_path,
                f"propagation_test_solves_{str(test_solves).lower()}"
                f"_aug_{str(aug).lower()}",
            )
            write_tables(
                header,
                tex_header,
                reference_rows + rows,
                f"{stem}.csv",
                f"{stem}.tex",
            )
            logger.info(f"Saved {stem}.csv and {stem}.tex")


if __name__ == "__main__":
    main()
