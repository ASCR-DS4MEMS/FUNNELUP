import argparse
import json
import os

from cases.common.pipeline import (
    n_solves_embedding,
    recipe_chain,
    run_name,
    step_path,
)
from cases.common.sa_channel import AUG_MODES
from cases.common.tables import single_cell, write_tables
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri

TEX_L = r"$\mathcal{L}$"
TEX_L_INF = r"$\mathcal{L}_{\infty}$"


def read_metric(metrics_path: str, name: str, key: str):
    """One validation metric of a run, None if the run has no metrics."""
    metrics_file = os.path.join(metrics_path, f"{name}.json")
    if not os.path.exists(metrics_file):
        logger.warning(f"\t{metrics_file} not found, reported as n/a")
        value = None
    else:
        with open(metrics_file) as f:
            value = json.load(f)["chi_val"][key]
    return value


def loss_cells(metrics_path: str, name: str) -> list[str]:
    """L and L_inf cells of one run."""
    cells = []
    for key in ["L", "L_inf"]:
        cells.append(single_cell(read_metric(metrics_path, name, key)))
    return cells


def main():
    parser = argparse.ArgumentParser(description="Validation-loss tables")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    recipes = recipe_chain(step_path(args.recipe, inp.train_recipe))
    inp_train = recipes["inp_train"]
    metrics_path = step_path(args.recipe, inp.metrics_path)

    # Sweep: one row per d (sweep_n_feat train and test solves, no
    # augmentation)
    rows = []
    for latent_dim in inp_train.latent_dim_sweep:
        name = run_name(inp_train.sweep_n_feat, True, "none", latent_dim)
        rows.append([str(latent_dim)] + loss_cells(metrics_path, name))
    stem = os.path.join(metrics_path, "val_loss_vs_d")
    write_tables(
        ["d", "L", "L_inf"],
        [r"$d$", TEX_L, TEX_L_INF],
        rows,
        f"{stem}.csv",
        f"{stem}.tex",
    )
    logger.info(f"Saved {stem}.csv and {stem}.tex")

    # Variations: per d, one table per (test_solves, aug) pair, one row per
    # n_feat
    if inp_train.latent_dim_variations is None:
        logger.info("latent_dim_variations not set: no variation tables")
        return
    for latent_dim in inp_train.latent_dim_variations:
        for test_solves in inp_train.variations_test_solves:
            for aug in AUG_MODES:
                rows = []
                for n_feat in recipes["inp_split"].n_feat_list:
                    name = run_name(n_feat, test_solves, aug, latent_dim)
                    # N_feat counts every solve used, test solves included
                    row = [str(n_solves_embedding(n_feat, test_solves))]
                    rows.append(row + loss_cells(metrics_path, name))
                stem = os.path.join(
                    metrics_path,
                    f"val_loss_d_{latent_dim}"
                    f"_test_solves_{str(test_solves).lower()}_aug_{aug}",
                )
                write_tables(
                    ["n_feat", "L", "L_inf"],
                    [r"$N_{\rm feat}$", TEX_L, TEX_L_INF],
                    rows,
                    f"{stem}.csv",
                    f"{stem}.tex",
                )
                logger.info(f"Saved {stem}.csv and {stem}.tex")


if __name__ == "__main__":
    main()
