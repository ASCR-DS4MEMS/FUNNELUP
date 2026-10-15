import json
import os
import shutil

import numpy as np

from cases.common.metrics import chi_losses
from cases.common.pipeline import (
    draw_uniform,
    load_embedding,
    load_split,
    model_folder,
    recipe_chain,
    run_arguments,
    run_name,
    step_path,
)
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.functions.lorenz63 import NonLinearLorenz63_RHS


def main():
    args = run_arguments("Validation L and L_inf of one run")
    inp = ri.basic_input(args.recipe)
    train_recipe = step_path(args.recipe, inp.train_recipe)
    recipes = recipe_chain(train_recipe)
    inp_train = recipes["inp_train"]
    inp_features = recipes["inp_features"]
    name = run_name(args.n_feat, args.test_solves, args.aug)
    log_folder = model_folder(train_recipe, name)
    with open(os.path.join(log_folder, "run.json")) as f:
        run_info = json.load(f)
    model = load_embedding(log_folder, inp_train.loss)
    functional_rhs = NonLinearLorenz63_RHS()

    # Validation xi (new draws) x validation features (held-out solves)
    stochastic_low = np.array(inp_features.stochastic_low)
    stochastic_high = np.array(inp_features.stochastic_high)
    stochastic_parameters_val = draw_uniform(
        stochastic_low,
        stochastic_high,
        inp.n_xi_val,
        inp.seed_xi_val,
    )
    split = load_split(
        recipes["split"], recipes["inp_split"].split_path, args.n_feat
    )
    feature_parameters_val = split["val"]["feature_parameters"].reshape(-1, 1)
    logger.info(
        f"L, L_inf of {name}: {inp.n_xi_val} xi x "
        f"{feature_parameters_val.shape[0]} features"
    )
    metrics = {
        "n_feat": args.n_feat,
        "test_solves": args.test_solves,
        "aug": args.aug,
        "n_solves_embedding": run_info["n_solves_embedding"],
        "n_xi_val": inp.n_xi_val,
        "n_features_val": feature_parameters_val.shape[0],
        "chi_val": chi_losses(
            model,
            functional_rhs,
            stochastic_parameters_val,
            feature_parameters_val,
            inp.batch_size_features,
        ),
    }
    logger.info(f"\t{metrics['chi_val']}")

    metrics_path = step_path(args.recipe, inp.metrics_path)
    os.makedirs(metrics_path, exist_ok=True)
    shutil.copy(args.recipe, os.path.join(metrics_path, "recipe.yml"))
    output_file = os.path.join(metrics_path, f"{name}.json")
    with open(output_file, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
