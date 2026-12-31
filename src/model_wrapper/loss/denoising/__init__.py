from src.registry import Registry

from ...flow import Flow
from .loss import DenoisingLoss, DenoisingLossCfg


_denoising_loss_registry = Registry(DenoisingLoss, DenoisingLossCfg)


def get_denoising_loss(cfg: DenoisingLossCfg, flow: Flow) -> DenoisingLoss:
    return _denoising_loss_registry.build(cfg, flow)


register_denoising_loss = _denoising_loss_registry.register


from .mse import MSE, MSECfg


__all__ = [
    "DenoisingLoss",
    "DenoisingLossCfg",
    "MSE",
    "MSECfg",
    "get_denoising_loss",
    "register_denoising_loss",
]
