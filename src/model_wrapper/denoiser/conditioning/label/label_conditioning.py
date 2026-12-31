from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TypeVar

from jaxtyping import Bool, Float, Int64
from torch import Tensor

from ..conditioning import Conditioning, ConditioningCfg


@dataclass
class LabelConditioningCfg(ConditioningCfg):
    pass


T = TypeVar("T", bound=LabelConditioningCfg)


class LabelConditioning(Conditioning[T], ABC):
    def __init__(
        self,
        cfg: T,
        d_out: int,
        num_labels: int
    ):
        super(LabelConditioning, self).__init__(cfg)
        self.d_out = d_out
        self.num_labels = num_labels

    @abstractmethod
    def embed(
        self,
        condition: Int64[Tensor, "batch"] | None = None,
        drop_mask: Bool[Tensor, "batch"] | None = None
    ) -> Float[Tensor, "#batch d_out"]:
        pass
