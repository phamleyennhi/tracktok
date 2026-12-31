from abc import abstractmethod
from dataclasses import dataclass
from typing import TypeVar

from jaxtyping import Float
from torch import Tensor

from ...flow import Flow

from ..loss import Loss, LossCfg


@dataclass
class DenoisingLossCfg(LossCfg):
    pass


T = TypeVar("T", bound=DenoisingLossCfg)


class DenoisingLoss(Loss[T]):
    def __init__(self, cfg: T, flow: Flow) -> None:
        super().__init__(cfg)
        self.flow = flow

    @abstractmethod
    def unweighted_loss(
        self,
        t: Float[Tensor, "*#batch"],
        eps: Float[Tensor, "*batch"],
        x: Float[Tensor, "*batch"],
        z_t: Float[Tensor, "*batch"],
        mean_target: Float[Tensor, "*batch"],
        mean_pred: Float[Tensor, "*batch"],
        v_pred: Float[Tensor, "*#batch"] | None,
    ) -> Float[Tensor, "*batch"]:
        pass
