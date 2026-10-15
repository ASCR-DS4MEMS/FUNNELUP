import argparse
import json
import os

from cases.common.pipeline import (
    n_solves_embedding,
    recipe_chain,
    run_name,
    step_path,
)
from cases.common.qoi import qoi_names_sa
from cases.common.sa_channel import AUG_MODES
from cases.common.tables import single_cell, write_tables
from funnelup import logger
from funnelup.basicutilityc import ReadInput as ri


def load_metrics(metrics_path: str, name: str) -> dict | None:
    """Propagation metrics of a run, None if the run has no metrics."""
    metrics_file = os.path.join(metrics_path, f"{name}.json")
    if not os.path.exists(metrics_file):
        logger.warning(f"\t{metrics_file} not found, reported as n/a")
        metrics = None
    else:
        with open(metrics_file) as f:
            metrics = json.load(f)
    return metrics


def embedded_cells(metrics: dict | None, n_qoi: int) -> list[str]:
    """W1 of the embedding and its fraction of the collapsed-input W1 (in
    percent), per QoI."""
    cells = []
    for i_qoi in range(n_qoi):
        if metrics is None:
            w1 = None
            fraction = None
        else:
            w1 = metrics["errors"]["embedded"]["w1"][i_qoi]
            fraction = 100.0 * metrics["w1_fraction_of_collapsed_error"][i_qoi]
        cells.append(single_cell(w1))
        cells.append(single_cell(fraction, number_format=".2f"))
    return cells


def best_test_loss(hpo_path: str, name: str) -> float | None:
    """Lowest test loss of the HPO of a run (best_params.json), None if the
    run has no HPO."""
    best_params_file = os.path.join(hpo_path, name, "best_params.json")
    if not os.path.exists(best_params_file):
        logger.warning(f"\t{best_params_file} not found, reported as n/a")
        loss = None
    else:
        with open(best_params_file) as f:
            loss = json.load(f)["best_value"]
    return loss


def write_propagation_tables(
    stem: str, header: list[str], tex_header: list[str], rows: list[list[str]]
):
    """Write a propagation table: the csv with every column (W1 and its
    fraction of the collapsed-input W1 per QoI), the LaTeX table with the
    fractions only (tex_header: first column, then one name per QoI)."""
    # Columns: first column, then (w1, fraction) per QoI
    tex_columns = [0] + list(range(2, len(header), 2))
    write_tables(header, header, rows, f"{stem}.csv", os.devnull)
    write_tables(
        [header[i] for i in tex_columns],
        tex_header,
        [[row[i] for i in tex_columns] for row in rows],
        os.devnull,
        f"{stem}.tex",
    )
    logger.info(f"Saved {stem}.csv and {stem}.tex")


def main():
    parser = argparse.ArgumentParser(description="Propagation tables")
    parser.add_argument("recipe", help="recipe of this step")
    args = parser.parse_args()
    inp = ri.basic_input(args.recipe)
    recipes = recipe_chain(step_path(args.recipe, inp.train_recipe))
    inp_train = recipes["inp_train"]
    metrics_path = step_path(args.recipe, inp.metrics_path)
    qoi_names = qoi_names_sa(inp.y_plus_targets)
    n_qoi = len(qoi_names)

    # LaTeX label of each QoI in the column names, e.g. U^+_{100}, with
    # braces around nu_t^* (no double subscript)
    tex_labels = []
    for field in ["U^+", r"{\nu_t^*}"]:
        for y_plus in inp.y_plus_targets:
            tex_labels.append(f"{field}_{{{y_plus:g}}}")
    header = []
    tex_header = []
    for qoi_name, tex_label in zip(qoi_names, tex_labels):
        header.append(f"w1_{qoi_name}")
        header.append(f"fraction_w1_{qoi_name}_percent")
        tex_header.append(f"$\\overline{{W_{{1}}}}({tex_label})$ (\\%)")

    # Runs of the sweep (one per d)
    sweep_names = {}
    for latent_dim in inp_train.latent_dim_sweep:
        sweep_names[latent_dim] = run_name(
            inp_train.sweep_n_feat, True, "none", latent_dim
        )

    # The noise floor and the collapsed input do not depend on the run:
    # read them from the first sweep run with metrics
    first_metrics = None
    for latent_dim in sweep_names:
        metrics = load_metrics(metrics_path, sweep_names[latent_dim])
        if first_metrics is None and metrics is not None:
            first_metrics = metrics
    assert first_metrics is not None, f"no sweep metrics in {metrics_path}"
    # Fraction of the collapsed-input W1, in percent: 0 for the floor, 100
    # for the collapsed input, by definition
    reference_rows = []
    for reference_name, reference_label, fraction in [
        ("noise_floor", "Noise floor", "0.00"),
        ("collapsed", "Collapsed input", "100.00"),
    ]:
        reference_row = [reference_label]
        for i_qoi in range(n_qoi):
            w1 = first_metrics["errors"][reference_name]["w1"][i_qoi]
            reference_row.append(f"{w1:.3g}")
            reference_row.append(fraction)
        reference_rows.append(reference_row)

    # Sweep: one row per d
    rows = []
    for latent_dim in sweep_names:
        metrics = load_metrics(metrics_path, sweep_names[latent_dim])
        rows.append([str(latent_dim)] + embedded_cells(metrics, n_qoi))
    write_propagation_tables(
        os.path.join(metrics_path, "propagation_vs_d"),
        ["d"] + header,
        [r"$d$"] + tex_header,
        reference_rows + rows,
    )

    # Variations: per d, one table per (test_solves, aug) pair, one row per
    # n_feat
    if inp_train.latent_dim_variations is None:
        logger.info("latent_dim_variations not set: no variation tables")
        return
    # d of the paper tables vs N_feat (None: none)
    paper_latent_dim = getattr(inp, "paper_latent_dim", None)
    for latent_dim in inp_train.latent_dim_variations:
        for test_solves in inp_train.variations_test_solves:
            for aug in AUG_MODES:
                rows = []
                for n_feat in recipes["inp_split"].n_feat_list:
                    name = run_name(n_feat, test_solves, aug, latent_dim)
                    metrics = load_metrics(metrics_path, name)
                    # N_feat counts every solve used, test solves included
                    row = [str(n_solves_embedding(n_feat, test_solves))]
                    rows.append(row + embedded_cells(metrics, n_qoi))
                stem = os.path.join(
                    metrics_path,
                    f"propagation_d_{latent_dim}"
                    f"_test_solves_{str(test_solves).lower()}_aug_{aug}",
                )
                stems = [stem]
                # Paper tables: at paper_latent_dim, without test solves,
                # propagation_vs_Nfeat (no augmentation) and
                # propagation_vs_Nfeat_transient
                if latent_dim == paper_latent_dim and not test_solves:
                    suffix = "" if aug == "none" else f"_{aug}"
                    stems.append(
                        os.path.join(
                            metrics_path, f"propagation_vs_Nfeat{suffix}"
                        )
                    )
                for stem in stems:
                    write_propagation_tables(
                        stem,
                        ["n_feat"] + header,
                        [r"$N_{\rm feat}$"] + tex_header,
                        reference_rows + rows,
                    )

    # Paper table vs d (manuscript Table 2): the runs of the paper PDFs vs d
    # (fig_pdfs_paper.py), at N_feat = paper_n_feat, without test solves, no
    # augmentation; one row per d, the W1 fraction per QoI and the best test
    # loss of the HPO of the run
    paper_n_feat = getattr(inp, "paper_n_feat", None)
    if paper_n_feat is None:
        logger.info("paper_n_feat not set: no paper table vs d")
        return
    hpo_path = step_path(
        step_path(args.recipe, inp.train_recipe), inp_train.hpo_path
    )
    rows = []
    for latent_dim in inp_train.latent_dim_variations:
        name = run_name(paper_n_feat, False, "none", latent_dim)
        metrics = load_metrics(metrics_path, name)
        loss = best_test_loss(hpo_path, name)
        rows.append(
            [str(latent_dim)]
            + embedded_cells(metrics, n_qoi)
            + [single_cell(loss, number_format=".2g")]
        )
    stem = os.path.join(metrics_path, "propagation_vs_d_paper")
    # csv: every column; LaTeX: d, the fraction per QoI and L_test
    full_header = ["d"] + header + ["L_test"]
    write_tables(full_header, full_header, rows, f"{stem}.csv", os.devnull)
    tex_columns = [0] + list(range(2, len(full_header) - 1, 2)) + [-1]
    write_tables(
        [full_header[i] for i in tex_columns],
        [r"$d$"] + tex_header + [r"$\mathcal{L}_{\rm test}$"],
        [[row[i] for i in tex_columns] for row in rows],
        os.devnull,
        f"{stem}.tex",
    )
    logger.info(f"Saved {stem}.csv and {stem}.tex")


if __name__ == "__main__":
    main()
