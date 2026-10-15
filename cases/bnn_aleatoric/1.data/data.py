import argparse
import os
import shutil

import numpy as np

from cases.common.pipeline import step_path
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def main():
    parser = argparse.ArgumentParser(description="Input subsets")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    data_path = step_path(args.recipe, inp.data_path)
    os.makedirs(data_path, exist_ok=True)
    shutil.copy(args.recipe, os.path.join(data_path, "recipe.yml"))

    dataset = np.load(step_path(args.recipe, inp.dataset_file))
    rng = np.random.default_rng(inp.seed_data)
    x_train_all = dataset["Xtrain"]
    train_rows = np.sort(
        rng.choice(x_train_all.shape[0], inp.n_train, replace=False)
    )
    x_test_all = dataset["Xtest"]
    test_val_rows = rng.choice(
        x_test_all.shape[0], inp.n_test + inp.n_val, replace=False
    )
    test_rows = np.sort(test_val_rows[: inp.n_test])
    val_rows = np.sort(test_val_rows[inp.n_test :])
    y_train_all = dataset["Ytrain"][:, 0]
    y_test_all = dataset["Ytest"][:, 0]
    subsets = {
        "x_train": x_train_all[train_rows],
        "y_train": y_train_all[train_rows],
        "x_test": x_test_all[test_rows],
        "y_test": y_test_all[test_rows],
        "x_val": x_test_all[val_rows],
        "y_val": y_test_all[val_rows],
        "train_rows": train_rows,
        "test_rows": test_rows,
        "val_rows": val_rows,
    }
    for name in ["train", "test", "val"]:
        logger.info(f"\t{name}: {subsets[f'x_{name}'].shape[0]} inputs")
    output_file = os.path.join(data_path, "features.npz")
    np.savez(output_file, **subsets)
    logger.info(f"Saved {output_file}")


if __name__ == "__main__":
    main()
