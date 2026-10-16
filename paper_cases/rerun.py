"""Rerun the runs of a paper case without touching the stored results.

A rerun has a tag; it writes everything to
paper_cases/data_resources/<case>/reruns/<tag>/<step>/ (an existing tag is
refused). Its recipes are copies of the paper recipes of the case
(paper_cases/<case>/<step>/recipes/recipe.yml) from its first step on,
with the outputs inside the rerun folder; the steps before it read the
stored results. Modes:

- retrain: train each run with its stored best hyperparameters
  (paper_cases/<case>/3.train/best_params), then metrics and propagation
  (the full-model reference ensembles are copied from the stored results);
- hpo: a new hyperparameter search per run (n_trials of the recipe, or
  --n_trials), training with its best trial, metrics and propagation;
- full: every step, from new full-model solves.

The commands are those of the run.sh scripts of the steps (pipeline code
in demo/<case>/ for Lorenz 63, Burgers and SA, paper_cases/<case>/ for the
BNN cases). The runs of a case are independent: -j N runs N of them at a
time (default 1, serial). For the SA solves, N_WORKERS=<n> in the
environment runs n solves at a time. Examples, from the repository root:

    python paper_cases/rerun.py burgers_lin --tag check --mode retrain \
        --runs N_feat_1_test_solves_false_aug_false
    python paper_cases/rerun.py lorenz63_nl --tag new_hpo --mode hpo -j 4
    python paper_cases/rerun.py bnn_epistemic --tag check --mode retrain
"""

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import yaml

PAPER = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(PAPER)
DATA = os.path.join(PAPER, "data_resources")
# Recipe keys of the outputs of a step (folders inside the step folder)
OUTPUT_KEYS = {
    "data_path",
    "split_path",
    "hpo_path",
    "models_path",
    "metrics_path",
    "figures_path",
    "propagation_path",
    "embeddings_path",
}
PIPELINE_STEPS = [
    "1.gen_features",
    "2.data_split",
    "3.train",
    "4.metrics",
    "5.propagation",
]
BNN_STEPS = ["1.data", "2.embed_analytical", "3.train", "4.metrics"]
CASES = {
    "lorenz63_lin": ("pipeline", PIPELINE_STEPS),
    "lorenz63_nl": ("pipeline", PIPELINE_STEPS),
    "burgers_lin": ("pipeline", PIPELINE_STEPS),
    "burgers_nl": ("pipeline", PIPELINE_STEPS),
    "sa_channel": ("pipeline", PIPELINE_STEPS),
    "bnn_epistemic": ("bnn", BNN_STEPS),
    "bnn_aleatoric": ("bnn", BNN_STEPS),
    "bnn_epistemic_latent": ("bnn_latent", ["3.train", "4.metrics"]),
}
ANALYTICAL_METHODS = ["nsr", "snr", "as_mean", "as_mse"]
# Full-model reference ensembles of step 5, copied in modes retrain and hpo
REFERENCE_ENSEMBLES = ["full_A.npz", "full_B.npz", "collapsed.npz"]


def run_arguments(case: str, run: str) -> list[str]:
    """Command-line arguments of the scripts for one run, from its name."""
    patterns = [
        (
            r"N_feat_(\d+)_test_solves_(true|false)_aug_(true|false)",
            ["--n_feat", "--test_solves", "--aug"],
        ),
        (
            r"N_feat_(\d+)_test_solves_(true|false)_aug_(none|transient)"
            r"_d_(\d+)",
            ["--n_feat", "--test_solves", "--aug", "--latent_dim"],
        ),
        (r"(mse)_d_(\d+)", ["--method", "--latent_dim"]),
        (r"(mse)", ["--method"]),
    ]
    for pattern, flags in patterns:
        match = re.fullmatch(pattern, run)
        if match:
            arguments = []
            for flag, value in zip(flags, match.groups()):
                arguments += [flag, value]
            return arguments
    raise ValueError(f"Unknown run name {run} (case {case})")


def stored_runs(case: str) -> list[str]:
    """Runs with stored best hyperparameters (every run of the paper)."""
    folder = os.path.join(PAPER, case, "3.train", "best_params")
    return sorted(os.listdir(folder))


def code_folder(case: str, step: str) -> str:
    """Folder of the scripts of a step."""
    # Pipeline code in demo/, BNN code in paper_cases/
    root = (
        os.path.join(REPO, "demo") if CASES[case][0] == "pipeline" else PAPER
    )
    return os.path.join(root, case, step)


def rerun_recipes(
    case: str, rerun_root: str, steps: list[str], args
) -> dict[str, str]:
    """Write the recipes of the rerun steps; return step -> recipe path."""
    recipes = {}
    for step in steps:
        source = os.path.join(PAPER, case, step, "recipes", "recipe.yml")
        source_step = os.path.dirname(os.path.dirname(source))
        target_step = os.path.join(rerun_root, step)
        target = os.path.join(target_step, "recipes", "recipe.yml")
        lines = []
        for line in open(source).read().splitlines(keepends=True):
            match = re.match(r"^(\w+):\s*(\S+)\s*$", line)
            if match:
                key, value = match.groups()
                new_value = None
                if key == "hpo_path" and args.mode == "retrain":
                    # Read the stored best hyperparameters (never written:
                    # no HPO in mode retrain)
                    new_value = os.path.relpath(
                        os.path.join(PAPER, case, "3.train", "best_params"),
                        target_step,
                    )
                elif key in OUTPUT_KEYS:
                    new_value = os.path.basename(value)
                elif key.endswith("_recipe"):
                    upstream = os.path.normpath(
                        os.path.join(source_step, value)
                    )
                    upstream_step = os.path.basename(
                        os.path.dirname(os.path.dirname(upstream))
                    )
                    upstream_case = os.path.basename(
                        os.path.dirname(
                            os.path.dirname(os.path.dirname(upstream))
                        )
                    )
                    if upstream_case == case and upstream_step in steps:
                        new_value = f"../{upstream_step}/recipes/recipe.yml"
                    else:
                        new_value = os.path.relpath(upstream, target_step)
                elif "/" in value and os.path.exists(
                    os.path.join(source_step, value)
                ):
                    new_value = os.path.relpath(
                        os.path.normpath(os.path.join(source_step, value)),
                        target_step,
                    )
                elif key == "n_trials" and args.n_trials is not None:
                    new_value = str(args.n_trials)
                elif key == "n_hpo_workers" and args.hpo_workers is not None:
                    new_value = str(args.hpo_workers)
                if new_value is not None:
                    line = f"{key}: {new_value}\n"
            lines.append(line)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w") as f:
            f.write("".join(lines))
        recipe = yaml.safe_load(open(target))
        if "n_hpo_workers" in recipe:
            assert recipe["n_trials"] % recipe["n_hpo_workers"] == 0, (
                f"n_trials ({recipe['n_trials']}) must be a multiple of "
                f"n_hpo_workers ({recipe['n_hpo_workers']}): use "
                "--n_trials and --hpo_workers"
            )
        recipes[step] = target
    return recipes


def command(case: str, step: str, script: str, recipe: str, extra=()):
    """One command: (folder of the script, argument list)."""
    folder = code_folder(case, step)
    if script == "hpo_parallel":
        arguments = [
            "bash",
            os.path.join(REPO, "demo", "common", "hpo_parallel.sh"),
        ]
    else:
        arguments = [sys.executable, script]
    return (folder, arguments + [recipe] + list(extra))


def plan(case: str, runs: list[str], recipes: dict[str, str], mode: str):
    """Commands of the rerun: (before, per run, after) lists of commands."""
    kind = CASES[case][0]
    before, per_run, after = [], {run: [] for run in runs}, []
    parallel_hpo = "n_hpo_workers" in yaml.safe_load(open(recipes["3.train"]))
    hpo_script = "hpo_parallel" if parallel_hpo else "hpo.py"
    if kind == "pipeline":
        if mode == "full":
            before.append(
                command(
                    case,
                    "1.gen_features",
                    "gen_features.py",
                    recipes["1.gen_features"],
                )
            )
            before.append(
                command(
                    case,
                    "2.data_split",
                    "data_split.py",
                    recipes["2.data_split"],
                )
            )
            before.append(
                command(
                    case,
                    "5.propagation",
                    "propagate_reference.py",
                    recipes["5.propagation"],
                )
            )
        for run in runs:
            run_args = run_arguments(case, run)
            if mode != "retrain":
                per_run[run].append(
                    command(
                        case,
                        "3.train",
                        hpo_script,
                        recipes["3.train"],
                        run_args,
                    )
                )
            per_run[run].append(
                command(
                    case, "3.train", "train.py", recipes["3.train"], run_args
                )
            )
            for script in ["metrics.py", "fig_test_loss.py"]:
                per_run[run].append(
                    command(
                        case,
                        "4.metrics",
                        script,
                        recipes["4.metrics"],
                        run_args,
                    )
                )
            scripts = [
                "propagate_embedded.py",
                "metrics_propagation.py",
                "fig_pdfs.py",
                "fig_corner.py",
            ]
            if case.startswith("lorenz63"):
                scripts.append("fig_w1_tau.py")
            for script in scripts:
                per_run[run].append(
                    command(
                        case,
                        "5.propagation",
                        script,
                        recipes["5.propagation"],
                        run_args,
                    )
                )
        after.append(
            command(case, "4.metrics", "tab_val_loss.py", recipes["4.metrics"])
        )
        after.append(
            command(
                case,
                "5.propagation",
                "tab_propagation.py",
                recipes["5.propagation"],
            )
        )
    else:
        if mode == "full" and kind == "bnn":
            before.append(
                command(case, "1.data", "data.py", recipes["1.data"])
            )
            before.append(
                command(
                    case,
                    "2.embed_analytical",
                    "embed.py",
                    recipes["2.embed_analytical"],
                )
            )
        for run in runs:
            run_args = run_arguments(case, run)
            if mode != "retrain":
                per_run[run].append(
                    command(
                        case,
                        "3.train",
                        hpo_script,
                        recipes["3.train"],
                        run_args,
                    )
                )
            per_run[run].append(
                command(
                    case, "3.train", "train.py", recipes["3.train"], run_args
                )
            )
            for script in ["metrics.py", "fig_method.py"]:
                per_run[run].append(
                    command(
                        case,
                        "4.metrics",
                        script,
                        recipes["4.metrics"],
                        run_args,
                    )
                )
        if kind == "bnn":
            for method in ANALYTICAL_METHODS:
                for script in ["metrics.py", "fig_method.py"]:
                    after.append(
                        command(
                            case,
                            "4.metrics",
                            script,
                            recipes["4.metrics"],
                            ["--method", method],
                        )
                    )
            after.append(
                command(
                    case,
                    "4.metrics",
                    "fig_active_subspace.py",
                    recipes["4.metrics"],
                )
            )
            after.append(
                command(
                    case,
                    "4.metrics",
                    "fig_parity_paper.py",
                    recipes["4.metrics"],
                )
            )
            if case == "bnn_epistemic":
                after.append(
                    command(
                        case,
                        "4.metrics",
                        "fig_directions_paper.py",
                        recipes["4.metrics"],
                    )
                )
        after.append(
            command(case, "4.metrics", "tab_metrics.py", recipes["4.metrics"])
        )
    return before, per_run, after


def execute(commands, log_file: str, env: dict):
    """Run commands in sequence, appending their output to log_file; stop
    at the first failure."""
    with open(log_file, "a") as log:
        for folder, arguments in commands:
            log.write(f"\n$ cd {folder} && {' '.join(arguments)}\n")
            log.flush()
            status = subprocess.run(
                arguments,
                cwd=folder,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            ).returncode
            if status != 0:
                raise RuntimeError(
                    f"failed ({status}): {' '.join(arguments)}; see {log_file}"
                )


def copy_reference_ensembles(case: str, recipes: dict[str, str]):
    """Copy the stored full-model ensembles of step 5 into the rerun."""
    stored_recipe = os.path.join(
        PAPER, case, "5.propagation", "recipes", "recipe.yml"
    )
    stored = os.path.join(
        os.path.dirname(os.path.dirname(stored_recipe)),
        yaml.safe_load(open(stored_recipe))["propagation_path"],
    )
    rerun_recipe = recipes["5.propagation"]
    target = os.path.join(
        os.path.dirname(os.path.dirname(rerun_recipe)),
        yaml.safe_load(open(rerun_recipe))["propagation_path"],
    )
    os.makedirs(target, exist_ok=True)
    for name in REFERENCE_ENSEMBLES:
        shutil.copy2(os.path.join(stored, name), os.path.join(target, name))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument(
        "--tag", required=True, help="name of the rerun folder"
    )
    parser.add_argument(
        "--mode", choices=["retrain", "hpo", "full"], required=True
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        help="run names (default: every stored run of the case)",
    )
    parser.add_argument(
        "-j", "--jobs", type=int, default=1, help="runs at a time (default 1)"
    )
    parser.add_argument(
        "--n_trials", type=int, help="HPO trials per run (default: recipe, 50)"
    )
    parser.add_argument(
        "--hpo_workers",
        type=int,
        help="HPO processes per run, SA and BNN (default: recipe, 10)",
    )
    parser.add_argument(
        "--dry_run", action="store_true", help="print the commands only"
    )
    args = parser.parse_args()

    kind, steps = CASES[args.case]
    first = 0 if args.mode == "full" else steps.index("3.train")
    steps = steps[first:]
    runs = args.runs if args.runs else stored_runs(args.case)
    known = stored_runs(args.case)
    for run in runs:
        run_arguments(args.case, run)
        if args.mode == "retrain":
            assert run in known, f"no stored best hyperparameters for {run}"
    rerun_root = os.path.join(DATA, args.case, "reruns", args.tag)
    if os.path.exists(rerun_root):
        sys.exit(
            f"{rerun_root} exists: choose another --tag (reruns are never overwritten)"
        )

    recipes = rerun_recipes(args.case, rerun_root, steps, args)
    before, per_run, after = plan(args.case, runs, recipes, args.mode)
    if args.dry_run:
        for folder, arguments in (
            before + [c for r in runs for c in per_run[r]] + after
        ):
            print(
                f"(cd {os.path.relpath(folder, REPO)} && {' '.join(arguments)})"
            )
        shutil.rmtree(rerun_root)
        # Leave no empty reruns folder behind
        if not os.listdir(os.path.dirname(rerun_root)):
            os.rmdir(os.path.dirname(rerun_root))
        return

    logs = os.path.join(rerun_root, "logs")
    os.makedirs(logs)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    with open(os.path.join(rerun_root, "rerun.json"), "w") as f:
        json.dump(
            {
                "case": args.case,
                "tag": args.tag,
                "mode": args.mode,
                "runs": runs,
                "n_trials": args.n_trials,
                "hpo_workers": args.hpo_workers,
                "jobs": args.jobs,
                "git_commit": commit,
                "date": datetime.datetime.now().isoformat(timespec="seconds"),
                "command": " ".join(sys.argv),
            },
            f,
            indent=2,
        )
    env = dict(os.environ)
    # Several solve processes at a time: one thread each
    if int(env.get("N_WORKERS", 1)) > 1:
        for variable in [
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ]:
            env.setdefault(variable, "1")
    print(
        f"Rerun {args.case} ({args.mode}, {len(runs)} runs) in {os.path.relpath(rerun_root, REPO)}"
    )
    if kind == "pipeline" and args.mode != "full":
        copy_reference_ensembles(args.case, recipes)
    execute(before, os.path.join(logs, "case.log"), env)

    def one_run(run):
        execute(per_run[run], os.path.join(logs, f"{run}.log"), env)
        print(f"  done: {run}")

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for future in [pool.submit(one_run, run) for run in runs]:
            future.result()
    execute(after, os.path.join(logs, "case.log"), env)
    print(f"Done: {os.path.relpath(rerun_root, REPO)}")


if __name__ == "__main__":
    main()
