import os

import numpy as np
from channelrans1d.rans import RANSSolver

from cases.common.qoi import qoi_sa
from funnelup import logger

# Order of the stochastic parameters xi (first columns of the MCMC samples)
SA_PARAMETER_NAMES = ["sigmav", "cb1", "cb2", "cw2", "cw3"]
# Same Re_tau as funnelup.functions.sa.SpalartAllmaras_RHS in steps 3 and 4
RE_TAU_ROUND = 5200
# Augmentation of the training features (--aug): none, or the intermediate
# pseudo-time states of the solves. No noise augmentation: noisy points leave
# the physical range (y* or nu_tilde* <= 0, chi up to 1e4 times its recorded
# values) and the float32 gradient of chi overflows there
AUG_MODES = ["none", "transient"]


def n_workers_from_slurm() -> int:
    """Read the number of parallel solve processes: SLURM_CPUS_PER_TASK in a
    job step started with srun -n 1 -c N (cases/common/solve_launcher.sh),
    else SLURM_NPROCS (the number of tasks of the job), else 1 (serial,
    outside Slurm). The script runs as one process on one node, which then
    uses that many cores."""
    # In a job step started with srun -c N (cases/common/solve_launcher.sh),
    # SLURM_CPUS_PER_TASK is N and SLURM_NPROCS is 1
    n_workers = int(
        os.environ.get(
            "SLURM_CPUS_PER_TASK", os.environ.get("SLURM_NPROCS", 1)
        )
    )
    # On Linux, the cores this process may use (Slurm CPU binding)
    if hasattr(os, "sched_getaffinity"):
        n_cores = len(os.sched_getaffinity(0))
        if n_workers > n_cores:
            logger.warning(
                f"SLURM_NPROCS = {n_workers} but this process may only use "
                f"{n_cores} cores (several nodes, or CPU binding)"
            )
    logger.info(f"{n_workers} parallel solve processes")
    return n_workers


def sa_features(
    y_plus: np.ndarray, re_tau: float, state: np.ndarray, n_points: int
) -> np.ndarray:
    """Features of one solver state on n_points log-spaced y+ points, as in
    demo/sa_mse/data_utils.py: wall point excluded, linear interpolation in
    y+.

    Parameters
    ----------
    y_plus : np.ndarray
        Solver grid in wall units, shape (ny,), y_plus[0] = 0 at the wall.
    re_tau : float
        Friction Reynolds number, y* = y+ / re_tau.
    state : np.ndarray
        Solver state [U+, nu_tilde*, dyU+, dyyU+, dynu*, dyynu*], each block
        of size ny, shape (6 ny,).
    n_points : int
        Number of feature points.

    Returns
    -------
    feature_parameters : np.ndarray
        Columns [dyU+, nu_tilde*, y*, dynu*, dyynu*] (the order of
        SpalartAllmaras_RHS), shape (n_points, 5).
    """
    ny = y_plus.shape[0]
    blocks = state.reshape(6, ny)
    y_wall_excluded = y_plus[1:]
    log_y = np.log(y_wall_excluded)
    y_points = np.exp(np.linspace(log_y.min(), log_y.max(), n_points))
    columns = []
    # Block indices of dyU+, nu_tilde*, dynu*, dyynu*
    for i_block in [2, 1, 4, 5]:
        columns.append(
            np.interp(y_points, y_wall_excluded, blocks[i_block, 1:])
        )
    columns.insert(2, y_points / re_tau)
    feature_parameters = np.stack(columns, axis=1)
    return feature_parameters


def solve_sa_channel(
    row: np.ndarray,
    steps: int,
    dt: float,
    residual_tolerance: float,
    n_feature_points: int,
    y_plus_targets: list[float] | None = None,
    transient: bool = False,
) -> dict:
    """ChannelRANS1D solve (pseudo-time march to steady state) at one xi.

    A solve fails (RuntimeError) if a state is not finite or if the norm of
    the residual dX/dt of the final state exceeds residual_tolerance (this
    also catches a march stopped early, whose remaining states are not
    filled).

    Parameters
    ----------
    row : np.ndarray
        Stochastic parameters, ordered as SA_PARAMETER_NAMES, shape (5,).
    steps : int
        Number of pseudo-time steps of run_simulation.
    dt : float
        Pseudo-time step of run_simulation.
    residual_tolerance : float
        Maximum residual norm of the final state.
    n_feature_points : int
        Number of feature points (log-spaced in y+).
    y_plus_targets : list[float] or None
        Wall distances of the QoIs (qoi_sa); None: no QoI.
    transient : bool
        True: also return the features of the intermediate states 1 to
        steps - 1.

    Returns
    -------
    result : dict
        ``y_plus`` (ny,), ``U_plus`` and ``nuT_star`` (ny,) of the final
        state, ``residual`` (norm), ``feature_parameters``
        (n_feature_points, 5) of the final state; with transient,
        ``feature_parameters_transient`` (steps - 1, n_feature_points, 5);
        with y_plus_targets, ``qoi``.
    """
    solver = RANSSolver(
        Re_tau_round=RE_TAU_ROUND,
        sa_params=dict(zip(SA_PARAMETER_NAMES, row)),
    )
    states = solver.run_simulation(steps=steps, dt=dt, verbose=False)
    sa_model = solver.sa_model
    ny = sa_model.ny
    if not np.all(np.isfinite(states)):
        raise RuntimeError("non-finite state")
    # get_dXdt modifies the wall values of its argument: pass a copy
    residual = np.linalg.norm(sa_model.get_dXdt(states[-1, : 2 * ny].copy()))
    if not residual <= residual_tolerance:
        raise RuntimeError(f"residual {residual:.3e} > {residual_tolerance}")

    final_state = states[-1]
    result = {
        "y_plus": sa_model.y_plus,
        "U_plus": final_state[:ny],
        "nuT_star": sa_model.get_nuT_star(final_state[ny : 2 * ny]),
        "residual": residual,
        "feature_parameters": sa_features(
            sa_model.y_plus, sa_model.Re_tau, final_state, n_feature_points
        ),
    }
    if transient:
        transient_features = []
        for state in states[1:-1]:
            transient_features.append(
                sa_features(
                    sa_model.y_plus, sa_model.Re_tau, state, n_feature_points
                )
            )
        result["feature_parameters_transient"] = np.array(transient_features)
    if y_plus_targets is not None:
        qoi = qoi_sa(
            sa_model.y_plus,
            result["U_plus"],
            result["nuT_star"],
            y_plus_targets,
        )
        result["qoi"] = qoi["qoi"]
    return result
