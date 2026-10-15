import json
import os
import shutil

import numpy as np

from cases.common.metrics import coverage, moment_errors, w1_per_qoi
from cases.common.pipeline import (
    load_training_data,
    run_arguments,
    run_name,
    step_path,
)
from cases.common.qoi import QOI_NAMES_BURGERS, shock_region_mask
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def successful(ensemble: dict, key: str) -> np.ndarray:
    return ensemble[key][ensemble["success"]]


def main():
    args = run_arguments("Propagation metrics of one run")
    inp = ri.basic_input(args.recipe)
    train_recipe = step_path(args.recipe, inp.train_recipe)
    name = run_name(args.n_feat, args.test_solves, args.aug)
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
        "qoi_names": QOI_NAMES_BURGERS,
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
    data = load_training_data(
        train_recipe, args.n_feat, args.test_solves, args.aug
    )
    metrics["n_solves_embedding"] = data["n_solves_embedding"]
    train_features = {
        "recorded": data["feature_parameters_train_recorded"],
        "augmented": data["feature_parameters_train"],
    }
    metrics["coverage"] = {}
    for ensemble_name in ["full_B", f"embedded_{name}"]:
        visited = successful(ensembles[ensemble_name], "feature_parameters")
        visited_shock = visited[
            shock_region_mask(visited, inp.shock_half_width)
        ]
        for train_name in train_features:
            all_faces = coverage(
                visited.reshape(-1, 1), train_features[train_name]
            )
            shock_faces = coverage(
                visited_shock.reshape(-1, 1), train_features[train_name]
            )
            metrics["coverage"][f"{ensemble_name}_vs_{train_name}"] = {
                "fraction_outside": all_faces["fraction_outside"],
                "fraction_outside_shock_region": shock_faces[
                    "fraction_outside"
                ],
                "visited_min": float(all_faces["visited_min"][0]),
                "visited_max": float(all_faces["visited_max"][0]),
                "train_min": float(all_faces["train_min"][0]),
                "train_max": float(all_faces["train_max"][0]),
            }

    # Failed solves and the Lipschitz diagnostics of the shock width
    metrics["failures"] = {}
    for ensemble_name in ensembles:
        n_failed = np.sum(~ensembles[ensemble_name]["success"])
        metrics["failures"][ensemble_name] = int(n_failed)
    n_level_crossings = []
    min_abs_slope = []
    for ensemble_name in ["full_A", "full_B", f"embedded_{name}"]:
        ensemble = ensembles[ensemble_name]
        n_level_crossings.append(
            np.max(successful(ensemble, "n_level_crossings"))
        )
        min_abs_slope.append(
            np.min(successful(ensemble, "min_abs_slope_at_levels"))
        )
    metrics["max_n_level_crossings"] = int(np.max(n_level_crossings))
    metrics["min_abs_slope_at_levels"] = float(np.min(min_abs_slope))

    metrics_path = step_path(args.recipe, inp.metrics_path)
    os.makedirs(metrics_path, exist_ok=True)
    shutil.copy(args.recipe, os.path.join(metrics_path, "recipe.yml"))
    output_file = os.path.join(metrics_path, f"{name}.json")
    with open(output_file, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
