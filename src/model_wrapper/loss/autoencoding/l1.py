from dataclasses import dataclass

from jaxtyping import Float

from src.type_extensions import DiagonalGaussian
from torch import Tensor


from . import AutoencodingLoss, AutoencodingLossCfg, register_loss
from torch.nn.functional import l1_loss


@dataclass
class L1Cfg(AutoencodingLossCfg):
    pass


@register_loss("l1", L1Cfg)
class L1(AutoencodingLoss[L1Cfg ]):
    def unweighted_loss(
        self,
        target: Float[Tensor, "*batch"],
        pred: Float[Tensor, "*batch"],
        latent_dist: DiagonalGaussian | None = None,
        channel_dim: int = -1,
        global_step: int = 0,
        for_discriminator: bool = False,
    ) -> Float[Tensor, ""]:
        return l1_loss(pred, target)
