from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from jaxtyping import Float
from torch import Tensor, nn


T = TypeVar("T")


class Discriminator(nn.Module, ABC, Generic[T]):
    cfg: T

    def __init__(self, cfg: T) -> None:
        super().__init__()
        self.cfg = cfg

    @abstractmethod
    def forward(
        self,
        input: Float[Tensor, "b nc d"]
        ) -> Float[Tensor, "b nc d"]:
        pass

    def trainable_modules(self) -> list[nn.Module]:
        """Return sub-modules whose parameters should be optimised / toggled.

        Override in subclasses with frozen backbones to return only the
        learnable parts (e.g. the classification head).
        """
        return [self]
