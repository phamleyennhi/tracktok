from src.registry import Registry

from .sampler import Sampler, SamplerCfg


_sampler_registry = Registry(Sampler, SamplerCfg)


def get_sampler(cfg: SamplerCfg) -> Sampler:
    return _sampler_registry.build(cfg)


register_sampler = _sampler_registry.register


from .fixed_sampler import FixedSampler, FixedSamplerCfg


__all__ = [
    "Sampler",
    "SamplerCfg",
    "FixedSampler",
    "FixedSamplerCfg",
    "get_sampler",
    "register_sampler",
]
