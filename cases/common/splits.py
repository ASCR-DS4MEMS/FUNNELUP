import numpy as np


def split_indices(
    n_samples: int, test_fraction: float, val_fraction: float, seed: int
) -> dict:
    """Split range(n_samples) into disjoint train/test/val index arrays.

    Parameters
    ----------
    n_samples : int
        Number of samples to split.
    test_fraction : float
        Fraction of the samples in the test split.
    val_fraction : float
        Fraction of the samples in the validation split.
    seed : int
        Seed of the random permutation.

    Returns
    -------
    indices : dict
        ``train``, ``test`` and ``val`` index arrays, each sorted.
    """
    assert n_samples > 0, "n_samples must be positive"
    assert test_fraction >= 0, "test_fraction must be >= 0"
    assert val_fraction >= 0, "val_fraction must be >= 0"
    assert test_fraction + val_fraction < 1, "no samples left for training"

    n_test = int(round(test_fraction * n_samples))
    n_val = int(round(val_fraction * n_samples))
    n_train = n_samples - n_test - n_val
    assert n_train > 0, "no samples left for training"

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_samples)
    indices = {
        "train": np.sort(permutation[:n_train]),
        "test": np.sort(permutation[n_train : n_train + n_test]),
        "val": np.sort(permutation[n_train + n_test :]),
    }
    return indices
