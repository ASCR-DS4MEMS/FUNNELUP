import random

import numpy as np
import torch

from cases.common.seeding import set_seed


def test_set_seed():
    set_seed(3)
    draws_first = (random.random(), np.random.rand(), torch.rand(1).item())
    set_seed(3)
    draws_second = (random.random(), np.random.rand(), torch.rand(1).item())
    assert draws_first == draws_second

    set_seed(4)
    draws_other = (random.random(), np.random.rand(), torch.rand(1).item())
    for first, other in zip(draws_first, draws_other):
        assert first != other
