import argparse
import os

import numpy as np
from prettyPlot.plotting import plt, pretty_labels, pretty_legend

from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri
from funnelup.functions.sa import SpalartAllmaras_RHS

# Linear closure in blue, nonlinear closure in red; thin, semi-transparent
# lines so that the overlapping solutions stay visible
VARIANTS = {
    "lin": ("Linear closure", "tab:blue"),
    "nl": ("Nonlinear closure", "tab:red"),
}
REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
LINEWIDTH = 0.8
ALPHA = 0.5
# Lorenz 63 and SA: fonts 4 pt larger than the prettyPlot defaults (labels
# 14, legend 13); Burgers at the defaults
FONT_SIZE = 18
LEGEND_FONT_SIZE = 17


def load_ensemble(results_path: str, case: str) -> dict:
    """Full-model ensemble A of the propagation step of a case (random
    draws of xi from p_xi), successful solves only."""
    ensemble = np.load(
        os.path.join(
            results_path, case, "5.propagation", "propagation", "full_A.npz"
        )
    )
    success = ensemble["success"]
    return {key: ensemble[key][success] for key in ensemble.files}


def save_figure(fig, figures_path: str, stem: str):
    """Save a figure as pdf and png, then close it."""
    os.makedirs(figures_path, exist_ok=True)
    for extension in ["pdf", "png"]:
        figure_file = os.path.join(figures_path, f"{stem}.{extension}")
        fig.savefig(figure_file, bbox_inches="tight")
        logger.info(f"Saved {figure_file}")
    plt.close(fig)


def add_legend(ax, fontsize: int = 13):
    """Legend with one entry per closure variant (empty labelled lines, so
    that pretty_legend finds them)."""
    for label, color in VARIANTS.values():
        ax.plot([], [], color=color, linewidth=2, label=label)
    pretty_legend(ax=ax, fontsize=fontsize, fontname="Times")


def plot_lorenz63(results_path: str, n_solutions: int, figures_path: str):
    """x, y and z against time for n_solutions trajectories of each closure."""
    # Final time of the solves, from the recipe of the full-model solves of
    # the pipeline (demo/; the results folders hold no recipes)
    t_final = ri.basic_input(
        os.path.join(
            REPO_ROOT,
            "demo",
            "lorenz63_lin",
            "1.gen_features",
            "recipes",
            "recipe.yml",
        )
    ).t_final
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for variant, (label, color) in VARIANTS.items():
        states = load_ensemble(results_path, f"lorenz63_{variant}")["states"]
        assert (
            states.shape[0] >= n_solutions
        ), f"fewer than {n_solutions} solves"
        times = np.linspace(0.0, t_final, states.shape[1])
        for i_component, ax in enumerate(axes):
            ax.plot(
                times,
                states[:n_solutions, :, i_component].T,
                color=color,
                linewidth=LINEWIDTH,
                alpha=ALPHA,
            )
    for ax, name in zip(axes, ["x", "y", "z"]):
        xlabel = "$t$" if name == "z" else ""
        pretty_labels(
            xlabel,
            f"${name}$",
            ax=ax,
            grid=False,
            fontname="Times",
            fontsize=FONT_SIZE,
        )
    add_legend(axes[0], fontsize=LEGEND_FONT_SIZE)
    fig.tight_layout()
    save_figure(fig, figures_path, "solutions_lorenz63")


def plot_burgers(results_path: str, n_solutions: int, figures_path: str):
    """u(x) for n_solutions steady solutions of each closure."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for variant, (label, color) in VARIANTS.items():
        ensemble = load_ensemble(results_path, f"burgers_{variant}")
        assert (
            ensemble["u"].shape[0] >= n_solutions
        ), f"fewer than {n_solutions} solves"
        ax.plot(
            ensemble["x"][:n_solutions].T,
            ensemble["u"][:n_solutions].T,
            color=color,
            linewidth=LINEWIDTH,
            alpha=ALPHA,
        )
    pretty_labels("$x$", "$u$", ax=ax, grid=False, fontname="Times")
    add_legend(ax)
    save_figure(fig, figures_path, "solutions_burgers")


def plot_sa(results_path: str, n_solutions: int, figures_path: str):
    """U+ and nu_tilde* against y+ for n_solutions converged solves of the
    SA channel (draws of xi from the posterior), side by side. nu_tilde* is
    the local feature of the solves (solver state interpolated on 100
    points equally spaced in log y+, wall excluded); U+ is on the solver
    grid."""
    ensemble_file = os.path.join(
        results_path,
        "sa_channel",
        "5.propagation",
        "propagation",
        "full_A.npz",
    )
    if not os.path.exists(ensemble_file):
        logger.warning(f"{ensemble_file} not found: no SA figure")
        return
    ensemble = load_ensemble(results_path, "sa_channel")
    assert (
        ensemble["U_plus"].shape[0] >= n_solutions
    ), f"fewer than {n_solutions} solves"
    # Features: columns [dyU+, nu_tilde*, y*, dynu*, dyynu*], y* = y+ / Re_tau
    re_tau = SpalartAllmaras_RHS(Re_tau_round=5200).Re_tau
    features = ensemble["feature_parameters"][:n_solutions]
    color = "tab:blue"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    # Wall point (y+ = 0) excluded from the log axis
    axes[0].plot(
        ensemble["y_plus"][:n_solutions, 1:].T,
        ensemble["U_plus"][:n_solutions, 1:].T,
        color=color,
        linewidth=LINEWIDTH,
        alpha=ALPHA,
    )
    axes[1].plot(
        re_tau * features[:, :, 2].T,
        features[:, :, 1].T,
        color=color,
        linewidth=LINEWIDTH,
        alpha=ALPHA,
    )
    for ax, ylabel in zip(axes, ["$U^+$", r"$\tilde{\nu}^*$"]):
        ax.set_xscale("log")
        pretty_labels(
            "$y^+$",
            ylabel,
            ax=ax,
            grid=False,
            fontname="Times",
            fontsize=FONT_SIZE,
        )
    fig.tight_layout()
    save_figure(fig, figures_path, "solutions_sa")


def main():
    parser = argparse.ArgumentParser(
        description="Full-model solutions of the Lorenz 63 and Burgers cases "
        "(linear closure in blue, nonlinear in red, on the same axes) and of "
        "the SA channel (if its ensemble exists)"
    )
    parser.add_argument(
        "--results",
        default="paper_cases/data_resources",
        help="folder of the case results",
    )
    parser.add_argument(
        "--figures_path", default="figures", help="output folder"
    )
    parser.add_argument(
        "--n_solutions", type=int, default=50, help="solutions per closure"
    )
    args = parser.parse_args()
    plot_lorenz63(args.results, args.n_solutions, args.figures_path)
    plot_burgers(args.results, args.n_solutions, args.figures_path)
    plot_sa(args.results, args.n_solutions, args.figures_path)


if __name__ == "__main__":
    main()
