import os
import sys

import numpy as np

from cases.common.augmentation import augment_features
from cases.common.seeding import set_seed
from cases.common.splits import split_indices
from gonue import logger
from gonue.basicutilityc import ReadInput as ri


def split_stochastic_parameters(inp) -> dict:
    """Draw the xi pool and split it into train/test/val and propagation sets.

    Parameters
    ----------
    inp : basic_input
        Recipe.

    Returns
    -------
    xi_sets : dict
        ``xi_train``, ``xi_test``, ``xi_val``, ``xi_propagation_A`` and
        ``xi_propagation_B``, each of shape (n, 2).
    """
    stochastic_low = np.array(inp.stochastic_low)
    stochastic_high = np.array(inp.stochastic_high)
    rng = np.random.default_rng(inp.seed_xi)
    xi_pool = rng.uniform(
        low=stochastic_low,
        high=stochastic_high,
        size=(inp.n_xi_pool, stochastic_low.shape[0]),
    )
    indices = split_indices(
        n_samples=inp.n_xi_pool,
        test_fraction=inp.xi_test_fraction,
        val_fraction=inp.xi_val_fraction,
        seed=inp.seed_xi,
    )
    xi_val = xi_pool[indices["val"]]
    n_propagation_samples = inp.n_propagation_samples
    assert xi_val.shape[0] >= 2 * n_propagation_samples, (
        f"xi_val has {xi_val.shape[0]} samples, need "
        f"2 * n_propagation_samples = {2 * n_propagation_samples}"
    )
    xi_sets = {
        "xi_train": xi_pool[indices["train"]],
        "xi_test": xi_pool[indices["test"]],
        "xi_val": xi_val,
        # Two independent ensembles: full model on A and on B gives the MC
        # noise floor; the embedded model runs on B
        "xi_propagation_A": xi_val[:n_propagation_samples],
        "xi_propagation_B": xi_val[
            n_propagation_samples : 2 * n_propagation_samples
        ],
    }
    return xi_sets


def split_feature_parameters(inp, features: dict) -> dict:
    """Split the features of the first n_feat training solves and add the
    synthetic training features.

    Parameters
    ----------
    inp : basic_input
        Recipe.
    features : dict
        Content of features.npz.

    Returns
    -------
    feature_sets : dict
        ``feature_parameters_train``, ``feature_parameters_test``,
        ``feature_parameters_train_synthetic`` and ``feature_parameters_val``,
        each of shape (n_points, 1), and the failed-solve counts.
    """
    success_train = features["success_train_solves"]
    success_val = features["success_val_solves"]
    successful_train_solves = np.flatnonzero(success_train)
    assert (
        successful_train_solves.shape[0] >= inp.n_feat
    ), f"only {successful_train_solves.shape[0]} successful training solves"
    selected_solves = successful_train_solves[: inp.n_feat]

    # One scalar feature (du/dx) per cell face
    solve_features = features["feature_parameters_train_solves"]
    n_per_sim = solve_features.shape[1]
    recorded = solve_features[selected_solves].reshape(-1, 1)
    indices = split_indices(
        n_samples=recorded.shape[0],
        test_fraction=inp.feature_test_fraction,
        val_fraction=0.0,
        seed=inp.seed_feature_split,
    )
    feature_parameters_train = recorded[indices["train"]]
    feature_parameters_test = recorded[indices["test"]]

    # Synthetic features for training only, appended at train time
    set_seed(inp.seed_augmentation)
    feature_parameters_train_synthetic = augment_features(
        feature_parameters_train,
        n_synthetic=inp.n_feat_aug * n_per_sim,
        noise_magnitude=inp.noise_magnitude,
    )

    val_solve_features = features["feature_parameters_val_solves"]
    feature_parameters_val = val_solve_features[success_val].reshape(-1, 1)

    feature_sets = {
        "feature_parameters_train": feature_parameters_train,
        "feature_parameters_test": feature_parameters_test,
        "feature_parameters_train_synthetic": (
            feature_parameters_train_synthetic
        ),
        "feature_parameters_val": feature_parameters_val,
        # Failed solves are excluded from the features, and reported here
        "n_failed_train_solves": np.sum(~success_train),
        "n_failed_val_solves": np.sum(~success_val),
    }
    return feature_sets


def main():
    inp = ri.basic_input(sys.argv[1])
    features = np.load(os.path.join(inp.data_path, "features.npz"))

    logger.info("Split xi")
    xi_sets = split_stochastic_parameters(inp)
    logger.info(f"Split features of the first {inp.n_feat} training solves")
    feature_sets = split_feature_parameters(inp, features)
    outputs = {**xi_sets, **feature_sets}
    for name in outputs:
        logger.info(f"\t{name}: shape {np.shape(outputs[name])}")

    output_file = os.path.join(inp.data_path, f"split_N{inp.n_feat}.npz")
    np.savez(
        output_file,
        n_feat=inp.n_feat,
        n_feat_aug=inp.n_feat_aug,
        noise_magnitude=inp.noise_magnitude,
        **outputs,
    )
    logger.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
