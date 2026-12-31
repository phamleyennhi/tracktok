from typing import Optional
import torch
import numpy as np


class DiagonalGaussianDistribution:
    def __init__(self, parameters, deterministic=True):
        self.device = parameters.device
        self.deterministic = deterministic

        self.mean, self.logvar = torch.chunk(parameters, 2, dim=-1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        # Compute exp in fp32 to avoid bf16 overflow (bf16 max ~65504)
        self.std = torch.exp(0.5 * self.logvar.float()).to(self.logvar.dtype)
        self.var = torch.exp(self.logvar.float()).to(self.logvar.dtype)

        if self.deterministic:
            self.var = self.std = torch.zeros_like(
                self.mean).to(device=self.device)

    def sample(self, generator: Optional[torch.Generator] = None) -> torch.FloatTensor:
        sample = torch.randn(self.mean.shape, generator=generator).to(device=self.device)
        x = self.mean + self.std * sample
        return x

    def kl(self):
        if self.deterministic:
            return torch.Tensor([0.0])
        return 0.5 * (torch.pow(self.mean, 2) + self.var - 1.0 - self.logvar)

    def nll(self, sample, dims=[1]):
        logtwopi = np.log(2.0 * np.pi)
        return 0.5 * torch.sum(
            logtwopi + self.logvar +
            torch.pow(sample - self.mean, 2) / self.var,
            dim=dims)

    def mode(self):
        return self.mean
