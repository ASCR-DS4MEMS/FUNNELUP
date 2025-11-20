import numpy as np

from gonue.functions.functional_parameters_sampler import (
    FunctionalParametersSamplerArray,
)


def make_posterior():
    posterior = np.random.uniform(low=-1.0, high=1.0, size=(3, 5))
    return posterior


def test_sampler_array():
    posterior = make_posterior()
    func_param_sampler = FunctionalParametersSamplerArray(posterior)
    samples_1 = func_param_sampler.sample(1)
    assert samples_1.shape == (1, 5)
    assert (
        np.amin(np.linalg.norm(posterior - samples_1.cpu().numpy(), axis=1))
        < 1e-6
    )
    samples_10 = func_param_sampler.sample(10)
    assert samples_10.shape == (10, 5)
    samples_100 = func_param_sampler.sample(100)
    assert samples_100.shape == (100, 5)
    samples_1000 = func_param_sampler.sample(1000)
    assert samples_1000.shape == (1000, 5)


if __name__ == "__main__":
    test_sampler_array()
