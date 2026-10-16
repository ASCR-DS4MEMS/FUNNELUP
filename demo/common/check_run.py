"""Check that a demo run went through every step (regression test): the HPO
study has its trials, the model, metrics, propagation results and figures
exist, and L, L_inf and the W1 of every QoI are finite. Usage:

    python check_run.py <output folder> <run> <n_trials>
"""

import argparse
import glob
import math
import os

import optuna
from summarize_run import run_summary


def check_run(output: str, run: str, n_trials: int) -> list[str]:
    """Problems found in a run (empty if none)."""
    problems = []
    expected_files = [
        f"3.train/hpo/{run}/best_params.json",
        f"3.train/models/{run}/model_best.pt",
        f"3.train/models/{run}/test_loss.csv",
        f"4.metrics/metrics/{run}.json",
        f"5.propagation/propagation/embedded_{run}.npz",
        f"5.propagation/propagation_metrics/{run}.json",
    ]
    for path in expected_files:
        if not os.path.exists(os.path.join(output, path)):
            problems.append(f"missing {path}")
    for step in ["4.metrics", "5.propagation"]:
        if not glob.glob(os.path.join(output, step, "figures", "*.png")):
            problems.append(f"no figure in {step}/figures")
    if n_trials > 0:
        storage = os.path.join(output, "3.train", "hpo", run, f"{run}.db")
        study = optuna.load_study(
            study_name=run, storage=f"sqlite:///{storage}"
        )
        n_complete = len(
            [t for t in study.trials if t.state.name == "COMPLETE"]
        )
        if n_complete != n_trials:
            problems.append(f"{n_complete} HPO trials, expected {n_trials}")
    if not problems:
        summary = run_summary(output, run)
        numbers = {"L": summary["L"], "L_inf": summary["L_inf"]}
        for qoi, w1 in summary["w1"].items():
            numbers[f"W1 {qoi}"] = w1["embedded"]
        for name, value in numbers.items():
            if not math.isfinite(value):
                problems.append(f"{name} = {value}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="output folder of the run")
    parser.add_argument("run", help="run name")
    parser.add_argument("n_trials", type=int, help="HPO trials of the run")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    problems = check_run(args.output, args.run, args.n_trials)
    if problems:
        raise SystemExit(f"{args.run}: " + "; ".join(problems))
    print(f"{args.run}: ok")


if __name__ == "__main__":
    main()
