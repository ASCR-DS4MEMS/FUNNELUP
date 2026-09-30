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


def select_solve_features(features: dict, split_name: str, n_solves: int):
    """
    Handle failures in forward runs when assembling the ensemble of solved

    Parameters
    ----------
    features : dict
        Content of features.npz.
    split_name : str
        ``train``, ``test`` or ``val``.
    n_solves : int
        Number of successful solves to use.

    Returns
    -------
    feature_parameters : np.ndarray
        Features, shape (n_solves * n_per_sim, 1).
    """
    success = features[f"success_{split_name}_solves"]
    successful_solves = np.flatnonzero(success)
    assert successful_solves.shape[0] >= n_solves, (
        f"only {successful_solves.shape[0]} successful {split_name} solves,"
        f" need {n_solves}"
    )
    selected_solves = successful_solves[:n_solves]
    solve_features = features[f"feature_parameters_{split_name}_solves"]
    # One scalar feature (du/dx) per cell face
    feature_parameters = solve_features[selected_solves].reshape(-1, 1)
    return feature_parameters


def split_feature_parameters(inp, features: dict) -> dict:
    """Collect the train/test/val features and the synthetic training
    features.

    Behavior depends on the 'test_features_from' input in the recipe
    if = test_solves: train on n_feat and test on addition n_feat solve
    if = train_solves: train on n_feat and test on the same n_feat
    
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
    feature_parameters_train = select_solve_features(
        features, "train", inp.n_feat
    )
    if inp.test_features_from == "test_solves":
        feature_parameters_test = select_solve_features(
            features, "test", inp.n_feat
        )
        solve_splits = ["train", "test", "val"]
    elif inp.test_features_from == "train_solves":
        # Test on the recorded (not augmented) train features; only
        # meaningful if training also sees synthetic features
        assert inp.n_feat_aug > 0, (
            "test_features_from: train_solves requires n_feat_aug > 0, "
            "otherwise the test features equal the training features"
        )
        feature_parameters_test = feature_parameters_train
        solve_splits = ["train", "val"]
    else:
        raise ValueError(
            f"Unknown test_features_from {inp.test_features_from}"
        )
    n_val_successful = int(np.sum(features["success_val_solves"]))
    feature_parameters_val = select_solve_features(
        features, "val", n_val_successful
    )

    # Synthetic features for training only, appended at train time
    n_per_sim = features["feature_parameters_train_solves"].shape[1]
    set_seed(inp.seed_augmentation)
    feature_parameters_train_synthetic = augment_features(
        feature_parameters_train,
        n_synthetic=inp.n_feat_aug * n_per_sim,
        noise_magnitude=inp.noise_magnitude,
    )

    feature_sets = {
        "feature_parameters_train": feature_parameters_train,
        "feature_parameters_test": feature_parameters_test,
        "feature_parameters_train_synthetic": (
            feature_parameters_train_synthetic
        ),
        "feature_parameters_val": feature_parameters_val,
    }
    # Failed solves are excluded from the features, and reported here
    for split_name in solve_splits:
        success = features[f"success_{split_name}_solves"]
        feature_sets[f"n_failed_{split_name}_solves"] = np.sum(~success)
    return feature_sets


def main():
    inp = ri.basic_input(sys.argv[1])
    features = np.load(os.path.join(inp.data_path, "features.npz"))

    logger.info("Split xi")
    xi_sets = split_stochastic_parameters(inp)
    logger.info(f"Collect features of {inp.n_feat} train and test solves")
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
