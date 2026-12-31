from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from jaxtyping import Bool, Shaped
import torch
from torch import nn, Tensor


@dataclass
class ConditioningCfg:
    dropout_prob: float = 0.0


T = TypeVar("T", bound=ConditioningCfg)


class Conditioning(nn.Module, Generic[T], ABC):
    def __init__(
        self,
        cfg: T
    ):
        assert 0 <= cfg.dropout_prob <= 1, "Dropout probability has to be in between 0 and 1"
        super(Conditioning, self).__init__()
        self.cfg = cfg

    @abstractmethod
    def embed(
        self,
        condition: Shaped[Tensor, "batch ..."] | None = None,
        drop_mask: Bool[Tensor, "batch"] | None = None
    ) -> Any:
        pass

    def forward(
        self,
        condition: Shaped[Tensor, "batch ..."] | None = None,
        drop_mask: Bool[Tensor, "batch"] | None = None
    ) -> Any:
        if condition is not None and drop_mask is None and self.training and self.cfg.dropout_prob > 0:
            drop_mask = torch.rand(condition.size(0), device=condition.device) < self.cfg.dropout_prob
        return self.embed(condition, drop_mask)

    def init_weights(self) -> None:
        pass
