import numpy as np
import torch

from funnelup import logger


class StochasticParametersSamplerArray(torch.nn.Module):
    def __init__(
        self,
        posterior_samples: torch.Tensor | np.ndarray,
        dtype: torch.dtype = torch.float32,
    ):

        logger.info("Creating parameter sampler (from posterior samples)")
        super(StochasticParametersSamplerArray, self).__init__()
        if isinstance(posterior_samples, np.ndarray):
            self.posterior_samples = torch.from_numpy(posterior_samples)
        else:
            self.posterior_samples = posterior_samples
        self.num_posterior_samples = len(posterior_samples)
        self.dtype = dtype

    def sample(self, num_samples: int) -> torch.Tensor:
        random_indices = torch.randint(
            0, self.num_posterior_samples, (num_samples,)
        )
        return (
            self.posterior_samples[random_indices]
            .reshape(num_samples, -1)
            .to(self.dtype)
        )


class StochasticParametersSamplerDistribution(torch.nn.Module):
    def __init__(
        self,
        posterior_distribution: torch.distributions.distribution.Distribution,
        dtype: torch.dtype = torch.float32,
    ):

        logger.info("Creating parameter sampler (from posterior distribution)")
        super(StochasticParametersSamplerDistribution, self).__init__()
        self.posterior_distribution = posterior_distribution
        self.dtype = dtype

    def sample(self, num_samples: int) -> torch.Tensor:
        return self.posterior_distribution.sample((num_samples,)).to(
            self.dtype
        )
