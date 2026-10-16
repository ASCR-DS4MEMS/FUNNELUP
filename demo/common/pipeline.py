import argparse
import json
import os

import numpy as np

from demo.common.augmentation import augment_features
from demo.common.seeding import set_seed
from funnelup.basicutilityc import ReadInput as ri
from funnelup.model.functional_encoder import FunctionalParametersEncoder
from funnelup.model.loss import mse_loss

# Training losses of the pipelines: mse only. The chi term of the loss is
# normalized by E_s[Var_xi(chi)] (normalized_loss_weights), defined for
# loss_weights [xi term, chi term]; the moment-matching and Wasserstein
# losses of funnelup.model.loss have more terms, with other scalings.
LOSSES = {
    "mse": mse_loss,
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


def run_arguments(
    description: str,
    aug_modes: list[str] | None = None,
    latent_dim: bool = False,
) -> argparse.Namespace:
    """Parse the recipe path and the run identity (n_feat, test_solves,
    aug, and latent_dim for the cases that vary it).

    Parameters
    ----------
    description : str
        Description of the script.
    aug_modes : list[str] or None
        None: --aug is true or false. Otherwise the allowed --aug values
        (e.g. none, noise, transient).
    latent_dim : bool
        True: the run also takes --latent_dim.

    Returns
    -------
    args : argparse.Namespace
        ``recipe`` (str), ``n_feat`` (int), ``test_solves`` (bool),
        ``aug`` (bool, or str with aug_modes) and, with latent_dim,
        ``latent_dim`` (int; None otherwise).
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
    if aug_modes is None:
        parser.add_argument(
            "--aug",
            type=bool_argument,
            required=True,
            help="true: augment the training features with synthetic points",
        )
    else:
        parser.add_argument(
            "--aug",
            choices=aug_modes,
            required=True,
            help="augmentation of the training features",
        )
    if latent_dim:
        parser.add_argument(
            "--latent_dim",
            type=int,
            required=True,
            help="dimension d of the embedded space",
        )
    args = parser.parse_args()
    if not latent_dim:
        args.latent_dim = None
    return args


def run_name(
    n_feat: int,
    test_solves: bool,
    aug: bool | str,
    latent_dim: int | None = None,
) -> str:
    """Name of a training run, e.g. N_feat_200_test_solves_true_aug_false,
    or N_feat_50_test_solves_true_aug_none_d_1 for the cases that vary the
    latent dimension."""
    name = (
        f"N_feat_{n_feat}"
        f"_test_solves_{str(test_solves).lower()}"
        f"_aug_{str(aug).lower()}"
    )
    if latent_dim is not None:
        name += f"_d_{latent_dim}"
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


def draw_rows(samples: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
    """Seeded draw of n_samples rows of samples, with replacement (iid
    draws from the empirical distribution of the samples).

    Parameters
    ----------
    samples : np.ndarray
        Samples of p_xi, e.g. MCMC samples, shape (n_available, D).
    n_samples : int
        Number of draws.
    seed : int
        Seed of the generator.

    Returns
    -------
    draws : np.ndarray
        Drawn rows, shape (n_samples, D).
    """
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, samples.shape[0], size=n_samples)
    return samples[indices]


def load_posterior_samples(recipe_path: str, inp) -> np.ndarray:
    """Samples of p_xi named in a features recipe: the first
    n_stochastic_parameters columns of the array samples_key of the npz file
    posterior_samples_path (relative to the step folder of the recipe)."""
    samples_file = step_path(recipe_path, inp.posterior_samples_path)
    samples = np.load(samples_file)[inp.posterior_samples_key]
    return samples[:, : inp.n_stochastic_parameters]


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


def flatten_solves(feature_parameters: np.ndarray) -> np.ndarray:
    """Features of several solves as one point per row: (n_solves,
    n_points) -> (n_solves * n_points, 1) for a scalar feature, (...,
    n_points, n_s) -> (..., n_s) for n_s features per point."""
    if feature_parameters.ndim == 2:
        flat = feature_parameters.reshape(-1, 1)
    else:
        flat = feature_parameters.reshape(-1, feature_parameters.shape[-1])
    return flat


def load_training_data(
    train_recipe: str,
    n_feat: int,
    test_solves: bool,
    aug: bool | str,
    draw_stochastic_parameters=None,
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
    aug : bool or str
        True or "noise": append augmentation_factor times as many synthetic
        points as recorded train points (recorded points plus uniform
        noise). "transient": append the features of the intermediate
        pseudo-time states of the train solves (feature_parameters_transient
        of the split). False or "none": no augmentation.
    draw_stochastic_parameters : callable or None
        (n_samples, seed) -> stochastic parameters (n_samples, D), for the
        fixed test and LBFGS pools. None: uniform draws on
        [stochastic_low, stochastic_high] of the features recipe.

    Returns
    -------
    data : dict
        ``feature_parameters_train_recorded``,
        ``feature_parameters_train_synthetic``, ``feature_parameters_train``
        (recorded then synthetic) and ``feature_parameters_test``, each of
        shape (n_points, n_s); ``stochastic_parameters_test`` and
        ``stochastic_parameters_lbfgs`` (fixed pools, (n, D));
        ``n_solves_embedding`` (full-model solves used for the features);
        with uniform draws, also ``stochastic_low``, ``stochastic_high``,
        ``stochastic_mean`` and ``stochastic_std`` (D,).
    """
    recipes = recipe_chain(train_recipe)
    inp = recipes["inp_train"]
    inp_split = recipes["inp_split"]
    inp_features = recipes["inp_features"]
    assert (
        n_feat in inp_split.n_feat_list
    ), f"n_feat={n_feat} is not in n_feat_list {inp_split.n_feat_list}"
    split = load_split(recipes["split"], inp_split.split_path, n_feat)

    # One point per row: flatten the solves
    feature_parameters_train = flatten_solves(
        split["train"]["feature_parameters"]
    )
    if test_solves:
        assert split["test"]["feature_parameters"].shape[0] > 0, (
            "test_solves true but the split has no test solves "
            "(max_n_test_solves: 0)"
        )
        feature_parameters_test = flatten_solves(
            split["test"]["feature_parameters"]
        )
    else:
        # Test on the recorded train features (with held-out test xi).
        # Without aug, the test features are the whole training set: the
        # test loss does not measure generalization over features
        feature_parameters_test = feature_parameters_train

    n_s = feature_parameters_train.shape[1]
    if aug is True or aug == "noise":
        set_seed(inp.seed_augmentation)
        feature_parameters_train_synthetic = augment_features(
            feature_parameters_train,
            n_synthetic=(
                inp.augmentation_factor * feature_parameters_train.shape[0]
            ),
            noise_magnitude=inp.noise_magnitude,
        )
    elif aug == "transient":
        # Intermediate states of the same train solves: no extra solve
        feature_parameters_train_synthetic = flatten_solves(
            split["train"]["feature_parameters_transient"]
        )
    elif aug is False or aug == "none":
        feature_parameters_train_synthetic = np.zeros((0, n_s))
    else:
        raise ValueError(f"Unknown augmentation {aug}")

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
        "n_solves_embedding": n_solves_embedding(n_feat, test_solves),
    }
    if draw_stochastic_parameters is None:
        stochastic_low = np.array(inp_features.stochastic_low)
        stochastic_high = np.array(inp_features.stochastic_high)
        data["stochastic_low"] = stochastic_low
        data["stochastic_high"] = stochastic_high
        # Moments of the uniform p_xi, to standardize xi
        data["stochastic_mean"] = 0.5 * (stochastic_low + stochastic_high)
        data["stochastic_std"] = (stochastic_high - stochastic_low) / np.sqrt(
            12.0
        )

        def draw_stochastic_parameters(n_samples, seed):
            return draw_uniform(
                stochastic_low, stochastic_high, n_samples, seed
            )

    data["stochastic_parameters_test"] = draw_stochastic_parameters(
        inp.n_xi_test, inp.seed_xi_test
    )
    data["stochastic_parameters_lbfgs"] = draw_stochastic_parameters(
        inp.n_xi_lbfgs, inp.seed_xi_lbfgs
    )
    return data


def model_folder(train_recipe: str, name: str) -> str:
    """Folder of the trained model of the run called name."""
    inp_train = ri.basic_input(train_recipe)
    folder = os.path.join(step_path(train_recipe, inp_train.models_path), name)
    return folder


def queued_params(recipe: str, inp) -> dict | None:
    """Hyperparameters of the first HPO trial (warm start), from the
    optional recipe key queued_params_file (a best_params.json, path
    relative to the step folder); None without that key."""
    queued_params_file = getattr(inp, "queued_params_file", None)
    if queued_params_file is None:
        params = None
    else:
        with open(step_path(recipe, queued_params_file)) as f:
            params = json.load(f)["best_params"]
    return params
