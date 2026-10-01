import numpy as np

from gonue import logger


def run_ensemble(solve_fn, stochastic_parameters: np.ndarray) -> dict:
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

    Returns
    -------
    results : dict
        One array per key of solve_fn, shape (n_runs, ...), plus
        ``stochastic_parameters`` and ``success`` (n_runs,).
    """
    n_runs = stochastic_parameters.shape[0]
    outputs = [None] * n_runs
    success = np.zeros(n_runs, dtype=bool)
    for i_run in range(n_runs):
        try:
            outputs[i_run] = solve_fn(stochastic_parameters[i_run])
        except (RuntimeError, ValueError) as err:
            logger.warning(f"\tRun {i_run} failed: {err}")
            continue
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


def run_until_successes(solve_fn, sample_fn, n_successes: int) -> dict:
    """Draw inputs with sample_fn and run solve_fn on each until n_successes
    runs succeed.

    solve_fn(row) returns a dict of arrays or scalars with the same keys and
    shapes for every row, and raises RuntimeError or ValueError on failure.
    A failed input is recorded and never retried; a new input is drawn.

    Parameters
    ----------
    solve_fn : callable
        Model evaluation, stochastic parameters (D,) -> dict.
    sample_fn : callable
        Draws one input, () -> stochastic parameters (D,).
    n_successes : int
        Number of successful runs to collect.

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
        row = sample_fn()
        try:
            output = solve_fn(row)
        except (RuntimeError, ValueError) as err:
            i_run = len(inputs) + len(failed_inputs)
            logger.warning(f"\tRun {i_run} failed: {err}")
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
