from dataclasses import dataclass

import torch

from jaxtyping import Float

from src.type_extensions import DiagonalGaussian
from torch import Tensor

from . import AutoencodingLoss, AutoencodingLossCfg, register_loss


@dataclass
class KLCfg(AutoencodingLossCfg):
    logvar_range: tuple[float, float] = (-10.0, 5.0)


@register_loss("kl", KLCfg)
class KL(AutoencodingLoss[KLCfg]):
    def unweighted_loss(
        self,
        target: Float[Tensor, "*batch"],
        pred: Float[Tensor, "*batch"],
        latent_dist: DiagonalGaussian,
        channel_dim: int = -1,
        global_step: int = 0,
        for_discriminator: bool = False,
    ) -> Float[Tensor, ""]:
        if latent_dist.logvar is None:
            raise ValueError("KL loss requires logvar to be set")
        # Compute in fp32 to avoid bf16 overflow in exp()
        mean_f = latent_dist.mean.float()
        logvar = torch.clamp(latent_dist.logvar.float(), *self.cfg.logvar_range)
        kl = 0.5 * (mean_f**2 + logvar.exp() - logvar - 1.0)
        return kl.mean()
