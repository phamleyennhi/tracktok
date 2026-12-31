from src.registry import Registry

from .loss import AutoencodingLoss, AutoencodingLossCfg


_autoencoding_loss_registry = Registry(AutoencodingLoss, AutoencodingLossCfg)


def get_autoencoding_loss(cfg: AutoencodingLossCfg) -> AutoencodingLoss:
    return _autoencoding_loss_registry.build(cfg)


register_loss = _autoencoding_loss_registry.register


from .kl import KL, KLCfg
from .lpips import LPIPS, LPIPSCfg
from .gan import GAN, GANCfg
from .l1 import L1, L1Cfg

__all__ = [
    "AutoencodingLoss",
    "AutoencodingLossCfg",
    "KL",
    "KLCfg",
    "L1",
    "L1Cfg",
    "LPIPS",
    "LPIPSCfg",
    "GAN",
    "GANCfg",
    "get_autoencoding_loss",
    "register_loss",
]
