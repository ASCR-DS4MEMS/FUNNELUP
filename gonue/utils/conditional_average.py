import numpy as np


def conditional_average(
    x: np.ndarray, y: np.ndarray, nbin: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the conditional average E[y | x] using linear-interpolation binning.

    Each data point contributes to its two nearest bin centres with weights
    inversely proportional to its distance from each centre.

    Parameters
    ----------
    x:
        Conditioning variable, shape (N,).
    y:
        Quantity to average, shape (N,).
    nbin:
        Number of bins.

    Returns
    -------
    x_bins:
        Bin centres, shape (nbin,).
    y_avg:
        Conditional average at each bin centre, shape (nbin,).
    """

    if len(x.shape) == 2 and x.shape[1] == 1:
        x = x[:, 0]
    if len(y.shape) == 2 and y.shape[1] == 1:
        y = y[:, 0]
    assert len(x.shape) == 1
    assert len(y.shape) == 1

    assert len(x) == len(
        y
    ), f"x and y must have the same length, got {len(x)} and {len(y)}"

    mag = np.amax(x) - np.amin(x)
    x_bins = np.linspace(
        np.amin(x) - mag / (2 * nbin),
        np.amax(x) + mag / (2 * nbin),
        nbin,
    )

    inds = np.digitize(x, x_bins)

    # Linear-interpolation weights
    a = np.abs(y - x_bins[inds - 1])
    b = np.abs(y - x_bins[inds])
    c = a + b
    a = a / c
    b = b / c

    weight = np.zeros(nbin)
    weight_val = np.zeros(nbin)
    for i in range(nbin):
        mask_a = inds == i
        mask_b = inds == i + 1
        weight[i] = np.sum(a[mask_a]) + np.sum(b[mask_b])
        weight_val[i] = np.sum(a[mask_a] * y[mask_a]) + np.sum(
            b[mask_b] * y[mask_b]
        )

    return x_bins, weight_val / weight
