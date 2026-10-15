import json
import os
import shutil

import numpy as np

from cases.common.metrics import coverage, moment_errors, w1_per_qoi
from cases.common.pipeline import (
    draw_rows,
    flatten_solves,
    load_posterior_samples,
    load_training_data,
    recipe_chain,
    run_arguments,
    run_name,
    step_path,
)
from cases.common.qoi import qoi_names_sa
from cases.common.sa_channel import AUG_MODES
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def successful(ensemble: dict, key: str) -> np.ndarray:
    return ensemble[key][ensemble["success"]]


def main():
    args = run_arguments(
        "Propagation metrics of one run",
        aug_modes=AUG_MODES,
        latent_dim=True,
    )
    inp = ri.basic_input(args.recipe)
    train_recipe = step_path(args.recipe, inp.train_recipe)
    name = run_name(args.n_feat, args.test_solves, args.aug, args.latent_dim)
    propagation_path = step_path(args.recipe, inp.propagation_path)
    ensembles = {}
    for ensemble_name in ["full_A", "full_B", "collapsed", f"embedded_{name}"]:
        ensembles[ensemble_name] = dict(
            np.load(os.path.join(propagation_path, f"{ensemble_name}.npz"))
        )
    embedded = ensembles[f"embedded_{name}"]
    metrics = {
        "n_feat": args.n_feat,
        "test_solves": args.test_solves,
        "aug": args.aug,
        "latent_dim": args.latent_dim,
        "qoi_names": qoi_names_sa(inp.y_plus_targets),
    }

    # W1 and moment errors per QoI, all against the full model on B: a
    # second full-model ensemble (A, the MC noise floor, minimal error), the
    # collapsed input (maximal error) and the embedding (on A)
    qoi_reference = successful(ensembles["full_B"], "qoi")
    compared = {
        "noise_floor": successful(ensembles["full_A"], "qoi"),
        "collapsed": successful(ensembles["collapsed"], "qoi"),
        "embedded": successful(embedded, "qoi"),
    }
    errors = {}
    for compared_name in compared:
        errors[compared_name] = moment_errors(
            qoi_reference, compared[compared_name]
        )
        errors[compared_name]["w1"] = w1_per_qoi(
            qoi_reference, compared[compared_name]
        )
    metrics["errors"] = {}
    for compared_name in errors:
        metrics["errors"][compared_name] = {}
        for key in errors[compared_name]:
            values = errors[compared_name][key].tolist()
            metrics["errors"][compared_name][key] = values
    # Position of the embedding W1 between the minimal (0) and the maximal
    # (1) W1, per QoI. Not computed for the moment errors: the collapsed
    # input can have a smaller mean error than the noise floor
    floor = errors["noise_floor"]["w1"]
    fraction = (errors["embedded"]["w1"] - floor) / (
        errors["collapsed"]["w1"] - floor
    )
    metrics["w1_fraction_of_collapsed_error"] = fraction.tolist()

    # Coverage of the features visited by the full and embedded models,
    # against the recorded and the augmented training features
    recipes = recipe_chain(train_recipe)
    posterior_samples = load_posterior_samples(
        recipes["gen_features"], recipes["inp_features"]
    )

    def draw_stochastic_parameters(n_samples, seed):
        return draw_rows(posterior_samples, n_samples, seed)

    data = load_training_data(
        train_recipe,
        args.n_feat,
        args.test_solves,
        args.aug,
        draw_stochastic_parameters=draw_stochastic_parameters,
    )
    metrics["n_solves_embedding"] = data["n_solves_embedding"]
    train_features = {
        "recorded": data["feature_parameters_train_recorded"],
        "augmented": data["feature_parameters_train"],
    }
    metrics["coverage"] = {}
    for ensemble_name in ["full_B", f"embedded_{name}"]:
        visited = flatten_solves(
            successful(ensembles[ensemble_name], "feature_parameters")
        )
        for train_name in train_features:
            result = coverage(visited, train_features[train_name])
            metrics["coverage"][f"{ensemble_name}_vs_{train_name}"] = {
                "fraction_outside": result["fraction_outside"],
                # Per feature [dyU+, nu_tilde*, y*, dynu*, dyynu*]
                "visited_min": result["visited_min"].tolist(),
                "visited_max": result["visited_max"].tolist(),
                "train_min": result["train_min"].tolist(),
                "train_max": result["train_max"].tolist(),
            }

    # Failed solves
    metrics["failures"] = {}
    for ensemble_name in ensembles:
        n_failed = np.sum(~ensembles[ensemble_name]["success"])
        metrics["failures"][ensemble_name] = int(n_failed)

    metrics_path = step_path(args.recipe, inp.metrics_path)
    os.makedirs(metrics_path, exist_ok=True)
    shutil.copy(args.recipe, os.path.join(metrics_path, "recipe.yml"))
    output_file = os.path.join(metrics_path, f"{name}.json")
    with open(output_file, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
