from src.registry import Registry

from .denoiser import Denoiser, DenoiserCfg


_denoiser_registry = Registry(Denoiser, DenoiserCfg)


def get_denoiser_class(cfg: DenoiserCfg) -> type[Denoiser]:
    return _denoiser_registry.get(cfg)


def get_denoiser(
    cfg: DenoiserCfg,
    d_in: int,
    d_out: int,
    num_tokens: int,
    num_classes: int | None = None
) -> Denoiser:
    denoiser: Denoiser = _denoiser_registry.build(
        cfg,
        d_in,
        d_out,
        num_tokens,
        num_classes
    )
    denoiser.init_weights()
    denoiser.freeze()
    return denoiser


register_denoiser = _denoiser_registry.register


from .dit.model import (
    DiTDenoiser,
    DiTDenoiserCfg,
    DiTFramePredictionDenoiser,
    DiTFramePredictionDenoiserCfg,
)

__all__ = [
    "Denoiser",
    "DenoiserCfg",
    "DiTDenoiser",
    "DiTDenoiserCfg",
    "DiTFramePredictionDenoiser",
    "DiTFramePredictionDenoiserCfg",
    "get_denoiser",
    "register_denoiser",
]
