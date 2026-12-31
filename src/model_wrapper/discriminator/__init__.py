from .discriminator import Discriminator
from .discriminator_dinov2 import DINOv2Discriminator, DINOv2DiscriminatorCfg

DiscriminatorCfg = DINOv2DiscriminatorCfg


def get_discriminator(discriminator_cfg: DiscriminatorCfg) -> Discriminator:
    return DINOv2Discriminator(discriminator_cfg)
