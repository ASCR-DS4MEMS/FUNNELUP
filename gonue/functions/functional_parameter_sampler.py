import torch

from gonue import logger


class FunctionalParameterSamplerArray(torch.nn.Module):
    def __init__(self, posterior_samples: torch.nn.Module):

        logger.info("Creating parameter sampler (from posterior samples)")
        super(FunctionalParameterSamplerArray, self).__init__()
        self.posterior_samples = posterior_samples
        self.num_posterior_samples = len(posterior_samples)

    def sample(self, num_samples: int) -> torch.Tensor:
        random_indices = torch.randint(
            0, self.num_posterior_samples, (num_samples,)
        )
        return self.posterior_samples[random_indices].reshape(num_samples, -1)


class FunctionalParameterSamplerDistribution(torch.nn.Module):
    def __init__(
        self,
        posterior_distribution: torch.distributions.distribution.Distribution,
    ):

        logger.info("Creating parameter sampler (from posterior distribution)")
        super(FunctionalParameterSamplerDistribution, self).__init__()
        self.posterior_distribution = posterior_distribution

    def sample(self, num_samples: int) -> torch.Tensor:
        return self.posterior_distribution.sample((num_samples,))
