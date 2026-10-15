import argparse
import os

from paper_cases.bnn_common.parameters import (
    aleatoric_parameter_labels,
    epistemic_parameter_labels,
)
from demo.common.qoi import qoi_names_lorenz63, qoi_names_sa
from demo.common.tables import write_tables
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri

CASES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def recipe(case: str, step: str) -> object:
    """Recipe of one step of one case."""
    return ri.basic_input(
        os.path.join(CASES_DIR, case, step, "recipes", "recipe.yml")
    )


def main():
    parser = argparse.ArgumentParser(description="Summary table of the cases")
    parser.add_argument(
        "--output",
        default="cases",
        help="output stem (csv and tex); separators inside cells are ';'",
    )
    args = parser.parse_args()

    lorenz = recipe("lorenz63_lin", "1.gen_features")
    lorenz_propagation = recipe("lorenz63_lin", "5.propagation")
    burgers = recipe("burgers_lin", "1.gen_features")
    sa = recipe("sa_channel", "1.gen_features")
    sa_train = recipe("sa_channel", "3.train")
    sa_propagation = recipe("sa_channel", "5.propagation")
    epistemic = recipe("bnn_epistemic", "4.metrics")
    aleatoric = recipe("bnn_aleatoric", "4.metrics")

    rows = [
        [
            "Lorenz-63 (lin. and nonlin.)",
            "unsteady ODE (chaotic)",
            "closure (w1 + w2) y or (w1 w2) y",
            f"{len(lorenz.stochastic_low)} -> 1",
            "uniform",
            "; ".join(qoi_names_lorenz63(lorenz_propagation.taus)),
            "MC floor; collapsed input",
        ],
        [
            "Burgers (lin. and nonlin.)",
            "steady PDE with a shock",
            "Smagorinsky nu_t with Cs = w1 + w2 or w1 w2",
            f"{len(burgers.stochastic_low)} -> 1",
            "uniform",
            "max |u_x|; shock width",
            "MC floor; collapsed input",
        ],
        [
            "SA channel",
            "steady RANS (1D)",
            "RHS of the nu_tilde equation",
            f"{sa.n_stochastic_parameters} -> "
            + "; ".join(str(d) for d in sa_train.latent_dim_sweep),
            "MCMC posterior samples",
            "; ".join(qoi_names_sa(sa_propagation.y_plus_targets)),
            "MC floor; collapsed input",
        ],
        [
            "BNN epistemic",
            "no forward model",
            "BNN output",
            f"{len(epistemic_parameter_labels())} -> 1",
            "mean-field Gaussian",
            "predictive distribution of chi",
            "MC floor; " + "; ".join(epistemic.methods),
        ],
        [
            "BNN epistemic + aleatoric",
            "no forward model",
            "BNN output (mean + aleatoric heads)",
            f"{len(aleatoric_parameter_labels())} -> 1",
            "mean-field Gaussian",
            "predictive distribution of chi",
            "MC floor; " + "; ".join(aleatoric.methods),
        ],
    ]
    header = ["case", "model", "chi", "D_to_d", "p_xi", "qois", "baselines"]
    tex_header = [
        "Case",
        "Model",
        r"$\chi$",
        r"$D \to d$",
        r"$p_\xi$",
        "QoIs",
        "Baselines",
    ]
    write_tables(
        header, tex_header, rows, f"{args.output}.csv", f"{args.output}.tex"
    )
    logger.info(f"Saved {args.output}.csv and {args.output}.tex")


if __name__ == "__main__":
    main()
