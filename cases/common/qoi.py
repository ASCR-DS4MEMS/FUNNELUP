import numpy as np

QOI_NAMES_BURGERS = ["max_slope", "shock_width"]


def level_crossing(x: np.ndarray, u: np.ndarray, level: float):
    """Location of the first crossing of u = level, by linear interpolation.

    Raises ValueError if u never crosses the level.

    Parameters
    ----------
    x : np.ndarray
        Grid, shape (nx,).
    u : np.ndarray
        Solution, shape (nx,).
    level : float
        Value of u.

    Returns
    -------
    x_crossing : float
        Location of the first crossing.
    n_crossings : int
        Number of crossings of the level.
    abs_slope : float
        |du/dx| on the cell of the first crossing.
    """
    # Find where the sign of u - level switch sign
    crossings = np.flatnonzero(np.diff(np.sign(u - level)))
    if crossings.shape[0] == 0:
        raise ValueError(f"u never crosses {level}")
    i_cell = crossings[0]
    slope = (u[i_cell + 1] - u[i_cell]) / (x[i_cell + 1] - x[i_cell])
    x_crossing = x[i_cell] + (level - u[i_cell]) / slope
    return x_crossing, crossings.shape[0], np.abs(slope)


def qoi_burgers(x: np.ndarray, u: np.ndarray) -> dict:
    """QoIs of a Burgers solution and their diagnostics.

    The QoIs are the maximum slope |du/dx| (central differences, as in
    Base_Burgers_Simulator) and the shock width, the distance between the
    crossings of u = 0.5 and u = -0.5. Raises ValueError if u does not cross
    0.5 or -0.5.

    Parameters
    ----------
    x : np.ndarray
        Grid, shape (nx,).
    u : np.ndarray
        Solution, shape (nx,).

    Returns
    -------
    result : dict
        ``qoi`` (2,) ordered as QOI_NAMES_BURGERS, ``n_level_crossings``
        (the largest number of crossings of u = 0.5 or u = -0.5) and
        ``min_abs_slope_at_levels`` (the smallest |du/dx| at those
        crossings). The shock width is Lipschitz in u when each level is
        crossed once with a slope bounded away from 0.
    """
    max_slope = np.abs(np.gradient(u, x)).max()
    x_upper, n_upper, abs_slope_upper = level_crossing(x, u, 0.5)
    x_lower, n_lower, abs_slope_lower = level_crossing(x, u, -0.5)
    result = {
        "qoi": np.array([max_slope, x_lower - x_upper]),
        "n_level_crossings": max(n_upper, n_lower),
        "min_abs_slope_at_levels": min(abs_slope_upper, abs_slope_lower),
    }
    return result


def shock_region_mask(feature_parameters: np.ndarray, half_width: int):
    """Mask of the faces within half_width faces of the steepest face of
    each Burgers solve.

    Parameters
    ----------
    feature_parameters : np.ndarray
        du/dx at the faces, one solve per row, shape (n_solves, n_faces).
    half_width : int
        Number of faces kept on each side of the steepest face.

    Returns
    -------
    mask : np.ndarray
        Boolean mask, shape (n_solves, n_faces).
    """
    n_faces = feature_parameters.shape[1]
    steepest = np.argmax(np.abs(feature_parameters), axis=1)
    faces = np.arange(n_faces)[None, :]
    mask = np.abs(faces - steepest[:, None]) <= half_width
    return mask


def qoi_names_lorenz63(taus: list[float]) -> list[str]:
    """Names of the Lorenz-63 QoIs: x, y and z at each time tau."""
    names = []
    for tau in taus:
        for component in ["x", "y", "z"]:
            names.append(f"{component}({tau:g})")
    return names


def qoi_lorenz63(
    times: np.ndarray, states: np.ndarray, taus: list[float]
) -> dict:
    """QoIs of a Lorenz-63 trajectory: x, y and z at each time tau, by
    linear interpolation in time.

    Parameters
    ----------
    times : np.ndarray
        Times of the trajectory, shape (n_points,).
    states : np.ndarray
        Trajectory (x, y, z), shape (n_points, 3).
    taus : list[float]
        Times of the QoIs, within [times[0], times[-1]].

    Returns
    -------
    result : dict
        ``qoi`` (3 * n_taus,) ordered as qoi_names_lorenz63(taus).
    """
    assert times[0] <= min(taus) and max(taus) <= times[-1], "tau out of range"
    qoi = []
    for tau in taus:
        for i_component in range(3):
            qoi.append(np.interp(tau, times, states[:, i_component]))
    result = {"qoi": np.array(qoi)}
    return result
