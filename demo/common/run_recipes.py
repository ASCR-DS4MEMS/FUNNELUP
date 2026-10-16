"""Recipes of one run of a demo case, written to an output folder.

The step recipes of the case (<case>/<step>/recipes/recipe.yml) are copied
to <output>/<step>/recipes/recipe.yml, with the outputs of each step inside
<output>/<step>/, the steps chained to each other, and the given recipe
values replaced (--set key=value, YAML values, in every step that has the
key). With --run, the best hyperparameters found on HPC for that run (or,
if it was not computed there, for the closest N_feat) are copied to
<output>/3.train/hpo/<run>/best_params.json, where train.py reads them, and
queued as the first trial of an HPO (queued_params_file). Usage, from a
case folder:

    python ../common/run_recipes.py . outputs --run <run name> \\
        --set max_n_train_solves=50 n_feat_list=[50]
"""

import argparse
import glob
import os
import re
import shutil

import yaml

# Recipe keys of the outputs of a step (folders inside the step folder)
OUTPUT_KEYS = {
    "data_path",
    "split_path",
    "hpo_path",
    "models_path",
    "metrics_path",
    "figures_path",
    "propagation_path",
}
RUN_PATTERN = re.compile(r"N_feat_(\d+)(_test_solves_.*)")


def closest_best_params(case_folder: str, run: str) -> str:
    """best_params.json of the HPC run with the same settings as run and
    the closest N_feat."""
    match = RUN_PATTERN.fullmatch(run)
    assert match, f"Unknown run name {run}"
    n_feat, rest = int(match.group(1)), match.group(2)
    candidates = {}
    for path in glob.glob(
        os.path.join(case_folder, "3.train", "hpc_best_params", "*")
    ):
        other = RUN_PATTERN.fullmatch(os.path.basename(path))
        if other and other.group(2) == rest:
            candidates[int(other.group(1))] = path
    assert candidates, f"no HPC best hyperparameters for runs like {run}"
    closest = min(candidates, key=lambda n: (abs(n - n_feat), n))
    return os.path.join(candidates[closest], "best_params.json")


def write_run_recipes(
    case_folder: str,
    output: str,
    values: dict,
    run: str | None = None,
) -> dict[str, str]:
    """Write the recipes of every step of the case to output; return
    step -> recipe path."""
    steps = sorted(
        os.path.basename(os.path.dirname(os.path.dirname(path)))
        for path in glob.glob(
            os.path.join(case_folder, "*", "recipes", "recipe.yml")
        )
    )
    if run is not None:
        best_params = closest_best_params(case_folder, run)
        values = dict(values)
        # Absolute paths: the output folder may be anywhere (e.g. a
        # temporary folder behind a symbolic link)
        values["queued_params_file"] = os.path.realpath(best_params)
    recipes = {}
    for step in steps:
        source = os.path.join(case_folder, step, "recipes", "recipe.yml")
        source_step = os.path.join(case_folder, step)
        target_step = os.path.join(output, step)
        lines = []
        keys = set()
        for line in open(source).read().splitlines(keepends=True):
            match = re.match(r"^(\w+):\s*(.*?)\s*$", line)
            if match:
                key, value = match.groups()
                keys.add(key)
                new_value = None
                if key in values:
                    new_value = yaml.safe_dump(
                        values[key], default_flow_style=True
                    ).strip()
                    new_value = new_value.removesuffix("\n...").strip()
                elif key in OUTPUT_KEYS:
                    new_value = os.path.basename(value)
                elif key.endswith("_recipe"):
                    upstream_step = os.path.basename(
                        os.path.dirname(
                            os.path.dirname(
                                os.path.normpath(
                                    os.path.join(source_step, value)
                                )
                            )
                        )
                    )
                    new_value = f"../{upstream_step}/recipes/recipe.yml"
                elif "/" in value and os.path.exists(
                    os.path.join(source_step, value)
                ):
                    new_value = os.path.realpath(
                        os.path.join(source_step, value)
                    )
                if new_value is not None:
                    line = f"{key}: {new_value}\n"
            lines.append(line)
        # Keys set but absent from this recipe: the warm start of 3.train
        if step == "3.train" and "queued_params_file" in values:
            if "queued_params_file" not in keys:
                lines.append(
                    "# Best hyperparameters found on HPC (first HPO trial)\n"
                    f"queued_params_file: {values['queued_params_file']}\n"
                )
        target = os.path.join(target_step, "recipes", "recipe.yml")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w") as f:
            f.write("".join(lines))
        recipes[step] = target
    if run is not None:
        # train.py reads the hyperparameters from hpo/<run>; an HPO run
        # (n_trials >= 1) replaces them with the best of its study
        hpo_path = yaml.safe_load(open(recipes["3.train"]))["hpo_path"]
        folder = os.path.join(output, "3.train", hpo_path, run)
        os.makedirs(folder, exist_ok=True)
        shutil.copy(best_params, os.path.join(folder, "best_params.json"))
    return recipes


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("case_folder", help="folder of the case")
    parser.add_argument("output", help="output folder of the run")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="recipe values to replace (YAML values)",
    )
    parser.add_argument(
        "--run", help="run name: copy and queue its HPC best hyperparameters"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="delete the output folder first if it exists",
    )
    args = parser.parse_args()
    if os.path.exists(args.output):
        if not args.clean:
            raise SystemExit(
                f"{args.output} exists: delete it, or rerun with CLEAN=1 "
                "(run_all.sh) / --clean"
            )
        shutil.rmtree(args.output)
    values = {}
    for item in args.set:
        key, value = item.split("=", 1)
        values[key] = yaml.safe_load(value)
    recipes = write_run_recipes(
        args.case_folder, args.output, values, run=args.run
    )
    for step, recipe in recipes.items():
        print(f"{step}: {recipe}")


if __name__ == "__main__":
    main()
