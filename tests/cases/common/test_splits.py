import numpy as np

from cases.common.splits import split_indices


def test_split_indices():
    indices = split_indices(
        n_samples=100, test_fraction=0.15, val_fraction=0.15, seed=0
    )
    assert len(indices["train"]) == 70
    assert len(indices["test"]) == 15
    assert len(indices["val"]) == 15

    # disjoint and covering all samples
    all_indices = np.concatenate(
        (indices["train"], indices["test"], indices["val"])
    )
    assert np.array_equal(np.sort(all_indices), np.arange(100))

    # same seed -> same split, different seed -> different split
    indices_same = split_indices(
        n_samples=100, test_fraction=0.15, val_fraction=0.15, seed=0
    )
    indices_other = split_indices(
        n_samples=100, test_fraction=0.15, val_fraction=0.15, seed=1
    )
    for name in ["train", "test", "val"]:
        assert np.array_equal(indices[name], indices_same[name])
    assert not np.array_equal(indices["train"], indices_other["train"])

    # two-way split
    indices = split_indices(
        n_samples=10, test_fraction=0.2, val_fraction=0.0, seed=0
    )
    assert len(indices["train"]) == 8
    assert len(indices["test"]) == 2
    assert len(indices["val"]) == 0
