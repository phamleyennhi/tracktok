from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from jaxtyping import Float, Bool, Int64

from torch import nn, Tensor
from torch.nn import Module

from .conditioning.label import LabelConditioningCfg, ParametersCfg, get_label_conditioning
from .embedding import EmbeddingCfg, get_embedding, EmbeddingSinusodalCfg

from src.misc.nn_module_tools import freeze


@dataclass
class DenoiserFreezeCfg:
    time_embedding: bool = False
    class_embedding: bool = False


F = TypeVar("F", bound=DenoiserFreezeCfg)

@dataclass
class DenoiserCfg:
    time_embedding: EmbeddingCfg = field(
        default_factory=EmbeddingSinusodalCfg
    )
    class_embedding: LabelConditioningCfg = field(
        default_factory=ParametersCfg
    )
    freeze: F = field(
        default_factory=DenoiserFreezeCfg
    )


T = TypeVar("T", bound=DenoiserCfg)


class Denoiser(Module, ABC, Generic[T]):
    cfg: T

    def __init__(
        self,
        cfg: T,
        d_in: int,
        d_out: int,
        num_tokens: int,
        num_classes: int | None = None
    ) -> None:
        super(Denoiser, self).__init__()
        self.cfg = cfg
        self.d_in = d_in
        self.d_out = d_out
        self.num_tokens = num_tokens
        self.labels = num_classes is not None

        self.time_embedding = get_embedding(cfg.time_embedding, self.d_t)
        if self.labels:
            self.class_embedding = get_label_conditioning(cfg.class_embedding, self.d_c, num_classes)
        else:
            self.class_embedding = None

    @property
    @abstractmethod
    def d_c(self) -> int:
        pass

    @property
    def d_t(self) -> int:
        return self.d_c

    def freeze(self) -> None:
        if self.cfg.freeze.time_embedding:
            freeze(self.time_embedding, eval=False)
        if self.cfg.freeze.class_embedding:
            freeze(self.class_embedding, eval=False)

    def on_sampling_start(self) -> None:
        # Hook for start of sampling
        return

    def on_sampling_end(self) -> None:
        # Hook for end of sampling
        return

    def embed_conditioning(
        self,
        label: Int64[Tensor, "batch"] | None = None,
        label_mask: Bool[Tensor, "batch"] | None = None
    ) -> Float[Tensor, "#batch d_c"] | None:
        emb = None
        if self.labels:
            emb = self.class_embedding(label, label_mask)
        return emb

    @abstractmethod
    def forward(
        self,
        x: Float[Tensor, "batch num_tokens d_in"], #tokens
        t: Float[Tensor, "batch"],
        frame_rate: Float[Tensor, "batch"],
        label: Int64[Tensor, "batch"] | None = None,
        label_drop_mask: Bool[Tensor, "batch"] | None = None,
        sample: bool = False,
    ) -> Float[Tensor, "batch num_tokens d_out"]:
        pass

    def init_weights(self) -> None:
        if self.labels:
            self.class_embedding.init_weights()

    @staticmethod
    def get_fsdp_auto_wrap_policy(
    ) -> set[type[nn.Module]] | Callable[[nn.Module, bool, int], bool] | None:
        return None
