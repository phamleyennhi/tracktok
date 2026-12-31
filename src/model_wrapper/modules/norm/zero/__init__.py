from src.registry import Registry

from .norm_0d import Norm0d, Norm0dCfg


_norm_0d_registry = Registry(Norm0d, Norm0dCfg)


def get_norm_0d(cfg: Norm0dCfg, dim: int) -> Norm0d:
    return _norm_0d_registry.build(cfg, dim)


register_norm_0d = _norm_0d_registry.register


__all__ = ["Norm0d", "Norm0dCfg", "get_norm_0d", "register_norm_0d"]


# Functionality for usage of PyTorch normalization layers
# as registered interface implementations
from types import new_class

from jaxtyping import Float
from torch import Tensor
from torch.nn import Module


def _register_pytorch_norm_0d(
    torch_cls: type[Module],
    name: str | None = None,
    cfg_cls: type[Norm0dCfg] | None = None,
    channel_key: str | None = None,
) -> type[Norm0d]:
    """
    Post-hoc interface implementations and registration
    using normalization layers from PyTorch
    """

    def __init__(self, cfg: Norm0dCfg, num_channels: int) -> None:
        # NOTE this order is essential to not re-initialize nn.Module (common parent class)
        # and as a result lose parameters (nn.Parameter attributes) initialized by torch_cls
        Norm0d.__init__(self, cfg, num_channels)
        if channel_key is None:
            # If no channel_key given, assume dimension to be first positional argument
            torch_cls.__init__(self, num_channels, **cfg.__dict__)
        else:
            torch_cls.__init__(self, **({channel_key: num_channels} | cfg.__dict__))

    def forward(
        self, input: Float[Tensor, "*batch dim"]
    ) -> Float[Tensor, "*batch dim"]:
        return torch_cls.forward(self, input)

    # dynamic torch_cls "re-definition" with Norm0d[cfg_cls] acting as "Mixin"
    cls = new_class(
        torch_cls.__name__,
        bases=(Norm0d[cfg_cls], torch_cls),
        exec_body=lambda ns: ns.update(
            {"_ignore_mro": True, "__init__": __init__, "forward": forward}
        ),
    )
    globals()[cls.__name__] = cls
    global __all__
    __all__.append(cls.__name__)
    __all__.append(cfg_cls.__name__)
    return register_norm_0d(name, cfg_cls, cls)


# Register important normalization layers
from dataclasses import dataclass

from torch.nn import LayerNorm as _LayerNorm, RMSNorm as _RMSNorm


@dataclass
class LayerNorm0dCfg(Norm0dCfg):
    eps: float = 1e-5
    elementwise_affine: bool = True
    bias: bool = True


LayerNorm0d: type[Norm0d[LayerNorm0dCfg]] = _register_pytorch_norm_0d(
    _LayerNorm, "layer", LayerNorm0dCfg
)


@dataclass
class RMSNorm0dCfg(Norm0dCfg):
    eps: float | None = None
    elementwise_affine: bool = True


RMSNorm0d: type[Norm0d[RMSNorm0dCfg]] = _register_pytorch_norm_0d(
    _RMSNorm, "rms", RMSNorm0dCfg
)
