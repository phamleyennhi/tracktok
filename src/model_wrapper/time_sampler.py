"""Logit-normal training times shared across the tokens of each clip."""

from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor


@dataclass
class LogitNormalCfg:
    name: Literal["logit_normal"] = "logit_normal"
    mean: float = 0.0
    std: float = 1.0


@dataclass
class TimeSamplerCfg:
    name: Literal["shared"] = "shared"
    scalar_time_sampler: LogitNormalCfg = field(default_factory=LogitNormalCfg)


class TimeSampler:
    def __init__(self, cfg: TimeSamplerCfg) -> None:
        self.cfg = cfg

    def __call__(
        self,
        *batch_size: int,
        num_variables: int,
        device: torch.device | str = "cpu",
    ) -> tuple[Tensor, Tensor]:
        dist = self.cfg.scalar_time_sampler
        t = torch.normal(dist.mean, dist.std, size=(*batch_size, 1), device=device).sigmoid_()
        t = t.repeat((1,) * len(batch_size) + (num_variables,))
        return t, torch.ones_like(t)
