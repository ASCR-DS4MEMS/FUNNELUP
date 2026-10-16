"""Key numbers of one demo run: validation L and L_inf of chi, and the W1
of each QoI between the full and the embedded models, next to the noise
floor and the collapsed input. Usage, with the output folder of run_all.sh
and the run name:

    python summarize_run.py <output> <run>
"""

import argparse
import json
import os


def run_summary(output: str, run: str) -> dict:
    """Validation losses and propagation W1 of a run."""
    with open(
        os.path.join(output, "4.metrics", "metrics", f"{run}.json")
    ) as f:
        losses = json.load(f)["chi_val"]
    with open(
        os.path.join(
            output, "5.propagation", "propagation_metrics", f"{run}.json"
        )
    ) as f:
        propagation = json.load(f)
    w1 = {}
    for i_qoi, qoi in enumerate(propagation["qoi_names"]):
        w1[qoi] = {
            source: propagation["errors"][source]["w1"][i_qoi]
            for source in ["embedded", "noise_floor", "collapsed"]
        }
    summary = {"L": losses["L"], "L_inf": losses["L_inf"], "w1": w1}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="output folder of run_all.sh")
    parser.add_argument("run", help="run name")
    args = parser.parse_args()
    summary = run_summary(args.output, args.run)
    print(f"\n{args.run}")
    print(
        f"  validation L = {summary['L']:.3g}, L_inf = {summary['L_inf']:.3g}"
    )
    header = ["W1 embedded", "noise floor", "collapsed"]
    print(f"  {'QoI':16s} " + " ".join(f"{h:>12s}" for h in header))
    for qoi, values in summary["w1"].items():
        print(
            f"  {qoi:16s} {values['embedded']:12.3g} "
            f"{values['noise_floor']:12.3g} {values['collapsed']:12.3g}"
        )


if __name__ == "__main__":
    main()
