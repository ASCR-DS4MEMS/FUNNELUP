import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from funnelup import logger


def try_solve(solve_fn, row: np.ndarray) -> tuple[dict | None, str | None]:
    """Run solve_fn on one input and catch a failure.

    Returns
    -------
    output : dict or None
        Output of solve_fn, None if it failed.
    error : str or None
        Message of the RuntimeError or ValueError raised by solve_fn, None if
        it succeeded.
    """
    try:
        return solve_fn(row), None
    except (RuntimeError, ValueError) as err:
        return None, str(err)


def try_solve_all(
    solve_fn, rows: np.ndarray, n_workers: int
) -> list[tuple[dict | None, str | None]]:
    """Run solve_fn on every row, in parallel over n_workers processes when
    n_workers > 1, and return the try_solve results in the order of the rows.
    In parallel, solve_fn must be picklable (a module-level function or a
    functools.partial of one)."""
    if n_workers == 1:
        results = [try_solve(solve_fn, row) for row in rows]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            results = list(
                executor.map(try_solve, [solve_fn] * len(rows), rows)
            )
    return results


def run_ensemble(
    solve_fn, stochastic_parameters: np.ndarray, n_workers: int = 1
) -> dict:
    """Run solve_fn on each row of stochastic_parameters and record failures.

    solve_fn(row) returns a dict of arrays or scalars with the same keys and
    shapes for every row, and raises RuntimeError or ValueError on failure.
    Failed runs are kept as NaN rows and flagged, never dropped or retried.

    Parameters
    ----------
    solve_fn : callable
        Model evaluation, stochastic parameters (D,) -> dict.
    stochastic_parameters : np.ndarray
        Inputs, shape (n_runs, D).
    n_workers : int
        Number of parallel processes (1: serial). The results do not depend
        on it.

    Returns
    -------
    results : dict
        One array per key of solve_fn, shape (n_runs, ...), plus
        ``stochastic_parameters`` and ``success`` (n_runs,).
    """
    n_runs = stochastic_parameters.shape[0]
    outputs = [None] * n_runs
    success = np.zeros(n_runs, dtype=bool)
    solves = try_solve_all(solve_fn, stochastic_parameters, n_workers)
    for i_run, (output, error) in enumerate(solves):
        if error is not None:
            logger.warning(f"\tRun {i_run} failed: {error}")
            continue
        outputs[i_run] = output
        success[i_run] = True
    logger.info(f"\t{np.sum(success)} / {n_runs} runs succeeded")
    assert np.any(success), "all runs failed"

    template = outputs[np.flatnonzero(success)[0]]
    results = {
        "stochastic_parameters": stochastic_parameters,
        "success": success,
    }
    for key in template:
        shape = (n_runs,) + np.shape(template[key])
        values = np.full(shape, np.nan)
        for i_run in np.flatnonzero(success):
            values[i_run] = outputs[i_run][key]
        results[key] = values
    return results


def run_until_successes(
    solve_fn, sample_fn, n_successes: int, n_workers: int = 1
) -> dict:
    """Draw inputs with sample_fn and run solve_fn on each until n_successes
    runs succeed.

    solve_fn(row) returns a dict of arrays or scalars with the same keys and
    shapes for every row, and raises RuntimeError or ValueError on failure.
    A failed input is recorded and never retried; a new input is drawn.

    In parallel (n_workers > 1), inputs are drawn in batches (as many as the
    successes still missing, at least n_workers) and their results are read
    in the order of the draws, stopping at the n_successes-th success; the
    inputs drawn after it are discarded. The results are therefore the same
    as in serial.

    Parameters
    ----------
    solve_fn : callable
        Model evaluation, stochastic parameters (D,) -> dict.
    sample_fn : callable
        Draws one input, () -> stochastic parameters (D,).
    n_successes : int
        Number of successful runs to collect.
    n_workers : int
        Number of parallel processes (1: serial).

    Returns
    -------
    results : dict
        One array per key of solve_fn, shape (n_successes, ...), in the
        order of the draws, plus ``stochastic_parameters``
        (n_successes, D) and ``stochastic_parameters_failed``
        (n_failed, D).
    """
    assert n_successes > 0, "n_successes must be positive"
    inputs = []
    outputs = []
    failed_inputs = []
    while len(outputs) < n_successes:
        if n_workers == 1:
            n_draws = 1
        else:
            n_draws = max(n_successes - len(outputs), n_workers)
        rows = np.array([sample_fn() for _ in range(n_draws)])
        for row, (output, error) in zip(
            rows, try_solve_all(solve_fn, rows, n_workers)
        ):
            if len(outputs) == n_successes:
                break
            if error is not None:
                i_run = len(inputs) + len(failed_inputs)
                logger.warning(f"\tRun {i_run} failed: {error}")
                failed_inputs.append(row)
                continue
            inputs.append(row)
            outputs.append(output)
    logger.info(f"\t{n_successes} runs succeeded, {len(failed_inputs)} failed")

    n_dimensions = np.shape(inputs[0])[0]
    results = {
        "stochastic_parameters": np.array(inputs),
        "stochastic_parameters_failed": np.reshape(
            np.array(failed_inputs), (len(failed_inputs), n_dimensions)
        ),
    }
    for key in outputs[0]:
        values = []
        for output in outputs:
            values.append(output[key])
        results[key] = np.array(values)
    return results


def successful_qoi(propagation_path: str, ensemble_name: str) -> np.ndarray:
    """QoIs of the successful solves only, shape (n, n_qoi)."""
    ensemble = np.load(os.path.join(propagation_path, f"{ensemble_name}.npz"))
    qoi = ensemble["qoi"][ensemble["success"]]
    return qoi
