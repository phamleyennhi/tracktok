from abc import abstractmethod
from dataclasses import dataclass
from typing import TypeVar

from jaxtyping import Float

from src.type_extensions import DiagonalGaussian
from torch import Tensor

from ..loss import Loss, LossCfg


@dataclass
class AutoencodingLossCfg(LossCfg):
    pass


T = TypeVar("T", bound=AutoencodingLossCfg)


class AutoencodingLoss(Loss[T]):
    @abstractmethod
    def unweighted_loss(
        self,
        target: Float[Tensor, "*batch"],
        pred: Float[Tensor, "*batch"],
        latent_dist: DiagonalGaussian | None = None,
        channel_dim: int = -1,
        global_step: int = 0,
        for_discriminator: bool = False,
    ) -> Float[Tensor, ""]:
        pass
