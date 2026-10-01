import argparse
import os

import numpy as np

from cases.common.augmentation import augment_features
from cases.common.seeding import set_seed
from gonue.basicutilityc import ReadInput as ri
from gonue.model.functional_encoder import FunctionalParametersEncoder
from gonue.model.loss import moment_match_loss, mse_loss, wass_loss

LOSSES = {
    "mse": mse_loss,
    "moment_match": moment_match_loss,
    "wass": wass_loss,
}


def step_path(recipe_path: str, relative_path: str) -> str:
    """Resolve a path written in a recipe, relative to the recipe's step
    directory (the parent of its recipes/ folder)."""
    step_dir = os.path.dirname(os.path.dirname(os.path.abspath(recipe_path)))
    return os.path.join(step_dir, relative_path)


def bool_argument(value: str) -> bool:
    """argparse type for the command-line values true and false."""
    if value in ["true", "True", "1"]:
        flag = True
    elif value in ["false", "False", "0"]:
        flag = False
    else:
        raise argparse.ArgumentTypeError(f"expected true or false: {value}")
    return flag


def run_arguments(description: str) -> argparse.Namespace:
    """Parse the recipe path and the run identity (n_feat, test_solves,
    aug).

    Parameters
    ----------
    description : str
        Description of the script.

    Returns
    -------
    args : argparse.Namespace
        ``recipe`` (str), ``n_feat`` (int), ``test_solves`` (bool) and
        ``aug`` (bool).
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("recipe", help="recipe of this step")
    parser.add_argument(
        "--n_feat",
        type=int,
        required=True,
        help="number of train (and test) full-model solves",
    )
    parser.add_argument(
        "--test_solves",
        type=bool_argument,
        required=True,
        help="true: test features from separate test solves, "
        "false: test features = train features",
    )
    parser.add_argument(
        "--aug",
        type=bool_argument,
        required=True,
        help="true: augment the training features with synthetic points",
    )
    args = parser.parse_args()
    return args


def run_name(n_feat: int, test_solves: bool, aug: bool) -> str:
    """Name of a training run, e.g. N_feat_200_test_solves_true_aug_false."""
    name = (
        f"N_feat_{n_feat}"
        f"_test_solves_{str(test_solves).lower()}"
        f"_aug_{str(aug).lower()}"
    )
    return name


def n_solves_embedding(n_feat: int, test_solves: bool) -> int:
    """Full-model solves used to build an embedding: n_feat train solves,
    plus n_feat test solves when the test features come from separate
    solves."""
    if test_solves:
        n_solves = 2 * n_feat
    else:
        n_solves = n_feat
    return n_solves


def draw_uniform(
    low: np.ndarray, high: np.ndarray, n_samples: int, seed: int
) -> np.ndarray:
    """Seeded draw of n_samples stochastic parameters from U(low, high).

    Parameters
    ----------
    low : np.ndarray
        Lower bounds, shape (D,).
    high : np.ndarray
        Upper bounds, shape (D,).
    n_samples : int
        Number of samples.
    seed : int
        Seed of the generator.

    Returns
    -------
    samples : np.ndarray
        Samples, shape (n_samples, D).
    """
    rng = np.random.default_rng(seed)
    samples = rng.uniform(low=low, high=high, size=(n_samples, low.shape[0]))
    return samples


def split_folder(split_recipe: str, split_path: str, n_feat: int) -> str:
    """Folder of the data split of one n_feat."""
    return os.path.join(
        step_path(split_recipe, split_path), f"N_feat_{n_feat}"
    )


def load_split(split_recipe: str, split_path: str, n_feat: int) -> dict:
    """Train, test and val solves of one n_feat.

    Parameters
    ----------
    split_recipe : str
        Path of the data-split recipe.
    split_path : str
        Output folder of the data split, relative to its step folder.
    n_feat : int
        Number of train (and test) solves.

    Returns
    -------
    split : dict
        ``train``, ``test`` and ``val``, each a dict with
        ``stochastic_parameters`` (n_solves, D) and ``feature_parameters``
        (n_solves, n_per_sim).
    """
    folder = split_folder(split_recipe, split_path, n_feat)
    assert os.path.isdir(folder), f"{folder} not found, run 2.data_split"
    split = {}
    for split_name in ["train", "test", "val"]:
        split[split_name] = dict(
            np.load(os.path.join(folder, f"{split_name}.npz"))
        )
    return split


def load_embedding(log_folder: str, loss: str) -> FunctionalParametersEncoder:
    """Trained encoder/decoder from the model_best.pt of a run folder, in
    eval mode."""
    model = FunctionalParametersEncoder.from_log_folder(
        log_folder,
        loss_fn=LOSSES[loss],
        checkpoint_file=os.path.join(log_folder, "model_best.pt"),
    )
    return model


def recipe_chain(train_recipe: str) -> dict:
    """Recipes upstream of the training step.

    Parameters
    ----------
    train_recipe : str
        Path of the training-step recipe.

    Returns
    -------
    recipes : dict
        ``train``, ``split`` and ``gen_features`` recipe paths, and the
        loaded recipes ``inp_train``, ``inp_split`` and ``inp_features``.
    """
    inp_train = ri.basic_input(train_recipe)
    split_recipe = step_path(train_recipe, inp_train.split_recipe)
    inp_split = ri.basic_input(split_recipe)
    gen_features_recipe = step_path(
        split_recipe, inp_split.gen_features_recipe
    )
    recipes = {
        "train": train_recipe,
        "split": split_recipe,
        "gen_features": gen_features_recipe,
        "inp_train": inp_train,
        "inp_split": inp_split,
        "inp_features": ri.basic_input(gen_features_recipe),
    }
    return recipes


def load_training_data(
    train_recipe: str, n_feat: int, test_solves: bool, aug: bool
) -> dict:
    """Features and stochastic parameters of one training run.

    Parameters
    ----------
    train_recipe : str
        Path of the training-step recipe.
    n_feat : int
        Number of train (and test) solves.
    test_solves : bool
        True: test features from the n_feat test solves. False: test
        features = recorded train features.
    aug : bool
        True: append augmentation_factor times as many synthetic points as
        recorded train points to the training features.

    Returns
    -------
    data : dict
        ``feature_parameters_train_recorded``,
        ``feature_parameters_train_synthetic``, ``feature_parameters_train``
        (recorded then synthetic) and ``feature_parameters_test``, each of
        shape (n_points, 1); ``stochastic_parameters_test`` and
        ``stochastic_parameters_lbfgs`` (fixed pools, (n, D));
        ``stochastic_low`` and ``stochastic_high`` (D,);
        ``n_solves_embedding`` (full-model solves used for the features).
    """
    recipes = recipe_chain(train_recipe)
    inp = recipes["inp_train"]
    inp_split = recipes["inp_split"]
    inp_features = recipes["inp_features"]
    assert (
        n_feat in inp_split.n_feat_list
    ), f"n_feat={n_feat} is not in n_feat_list {inp_split.n_feat_list}"
    split = load_split(recipes["split"], inp_split.split_path, n_feat)

    # One scalar feature per point: flatten the solves
    feature_parameters_train = split["train"]["feature_parameters"].reshape(
        -1, 1
    )
    if test_solves:
        feature_parameters_test = split["test"]["feature_parameters"].reshape(
            -1, 1
        )
    else:
        # Test on the recorded train features (with held-out test xi).
        # Without aug, the test features are the whole training set: the
        # test loss does not measure generalization over features
        feature_parameters_test = feature_parameters_train

    if aug:
        set_seed(inp.seed_augmentation)
        feature_parameters_train_synthetic = augment_features(
            feature_parameters_train,
            n_synthetic=(
                inp.augmentation_factor * feature_parameters_train.shape[0]
            ),
            noise_magnitude=inp.noise_magnitude,
        )
    else:
        feature_parameters_train_synthetic = np.zeros((0, 1))

    stochastic_low = np.array(inp_features.stochastic_low)
    stochastic_high = np.array(inp_features.stochastic_high)
    data = {
        "feature_parameters_train_recorded": feature_parameters_train,
        "feature_parameters_train_synthetic": (
            feature_parameters_train_synthetic
        ),
        "feature_parameters_train": np.concatenate(
            (feature_parameters_train, feature_parameters_train_synthetic),
            axis=0,
        ),
        "feature_parameters_test": feature_parameters_test,
        "stochastic_parameters_test": draw_uniform(
            stochastic_low, stochastic_high, inp.n_xi_test, inp.seed_xi_test
        ),
        "stochastic_parameters_lbfgs": draw_uniform(
            stochastic_low, stochastic_high, inp.n_xi_lbfgs, inp.seed_xi_lbfgs
        ),
        "stochastic_low": stochastic_low,
        "stochastic_high": stochastic_high,
        "n_solves_embedding": n_solves_embedding(n_feat, test_solves),
    }
    return data


def model_folder(train_recipe: str, name: str) -> str:
    """Folder of the trained model of the run called name."""
    inp_train = ri.basic_input(train_recipe)
    folder = os.path.join(step_path(train_recipe, inp_train.models_path), name)
    return folder
