from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypeVar

from jaxtyping import Float
from torch import Tensor


@dataclass
class LossCfg:
    weight: float | int = 1
    apply_after_step: int = 0


T = TypeVar("T", bound=LossCfg)


class Loss(Generic[T], ABC):
    def __init__(self, cfg: T) -> None:
        self.cfg = cfg

    def is_active(self, global_step: int) -> bool:
        return self.cfg.apply_after_step <= global_step

    @abstractmethod
    def unweighted_loss(self, *args, **kwargs) -> Float[Tensor, "..."]:
        pass

    def __call__(
        self, *args, global_step: int = 0, **kwargs
    ) -> Float[Tensor, "..."] | float | int:
        # Before the specified step, don't apply the loss.
        if not self.is_active(global_step) or self.cfg.weight == 0:
            return 0
        loss = self.unweighted_loss(*args, **kwargs)
        return self.cfg.weight * loss
