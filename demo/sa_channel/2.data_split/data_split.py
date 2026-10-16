import argparse
import os
import shutil

import numpy as np

from demo.common.pipeline import split_folder, step_path
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def main():
    parser = argparse.ArgumentParser(description="Train/test/val splits")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    gen_features_recipe = step_path(args.recipe, inp.gen_features_recipe)
    inp_features = ri.basic_input(gen_features_recipe)
    features = np.load(
        os.path.join(
            step_path(gen_features_recipe, inp_features.data_path),
            "features.npz",
        )
    )

    # make sure the feature file is correct
    n_train = inp_features.max_n_train_solves
    n_test = inp_features.max_n_test_solves
    n_val = inp_features.n_val_solves
    n_solves = features["stochastic_parameters"].shape[0]
    n_expected = n_train + n_test + n_val
    assert (
        n_solves == n_expected
    ), f"features.npz has {n_solves} solves, expected {n_expected}"

    first_solve = {"train": 0, "test": n_train, "val": n_train + n_test}

    for n_feat in inp.n_feat_list:
        assert n_feat <= n_train, f"n_feat={n_feat} > {n_train} train solves"
        # No test solves (max_n_test_solves: 0): the runs test on the train
        # features (test_solves false) and the test split is empty
        assert (
            n_test == 0 or n_feat <= n_test
        ), f"n_feat={n_feat} > {n_test} test solves"
        folder = split_folder(args.recipe, inp.split_path, n_feat)
        os.makedirs(folder, exist_ok=True)
        shutil.copy(args.recipe, os.path.join(folder, "recipe.yml"))
        logger.info(f"Split of n_feat={n_feat}")
        for split_name in ["train", "test", "val"]:
            if split_name == "val":
                n_split = n_val
            elif split_name == "train":
                n_split = n_feat
            elif split_name == "test":
                n_split = min(n_feat, n_test)
            start = first_solve[split_name]
            solves = slice(start, start + n_split)
            output_file = os.path.join(folder, f"{split_name}.npz")
            np.savez(
                output_file,
                stochastic_parameters=features["stochastic_parameters"][
                    solves
                ],
                feature_parameters=features["feature_parameters"][solves],
                # Intermediate pseudo-time states (transient augmentation)
                feature_parameters_transient=features[
                    "feature_parameters_transient"
                ][solves],
            )
            logger.info(f"\t{split_name}: {n_split} solves")


if __name__ == "__main__":
    main()
