import json
import os
import shutil

from cases.common.metrics import chi_losses
from cases.common.pipeline import (
    draw_rows,
    flatten_solves,
    load_embedding,
    load_posterior_samples,
    load_split,
    model_folder,
    recipe_chain,
    run_arguments,
    run_name,
    step_path,
)
from cases.common.sa_channel import AUG_MODES, RE_TAU_ROUND
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.functions.sa import SpalartAllmaras_RHS


def main():
    args = run_arguments(
        "Validation L and L_inf of one run",
        aug_modes=AUG_MODES,
        latent_dim=True,
    )
    inp = ri.basic_input(args.recipe)
    train_recipe = step_path(args.recipe, inp.train_recipe)
    recipes = recipe_chain(train_recipe)
    inp_train = recipes["inp_train"]
    name = run_name(args.n_feat, args.test_solves, args.aug, args.latent_dim)
    log_folder = model_folder(train_recipe, name)
    with open(os.path.join(log_folder, "run.json")) as f:
        run_info = json.load(f)
    model = load_embedding(log_folder, inp_train.loss)
    functional_rhs = SpalartAllmaras_RHS(Re_tau_round=RE_TAU_ROUND)

    # Validation xi (new draws) x validation features (held-out solves)
    posterior_samples = load_posterior_samples(
        recipes["gen_features"], recipes["inp_features"]
    )
    stochastic_parameters_val = draw_rows(
        posterior_samples, inp.n_xi_val, inp.seed_xi_val
    )
    split = load_split(
        recipes["split"], recipes["inp_split"].split_path, args.n_feat
    )
    feature_parameters_val = flatten_solves(split["val"]["feature_parameters"])
    logger.info(
        f"L, L_inf of {name}: {inp.n_xi_val} xi x "
        f"{feature_parameters_val.shape[0]} features"
    )
    metrics = {
        "n_feat": args.n_feat,
        "test_solves": args.test_solves,
        "aug": args.aug,
        "latent_dim": args.latent_dim,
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
