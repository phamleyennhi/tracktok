from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from typing import Generic, Literal, TypeVar

from jaxtyping import Bool, Float, Int64
import torch
from torch import Tensor
from torch.nn import Module


@dataclass
class PosEmbeddingCfg:
    """NOTE assumes xy coordinates and therefore (width, height) as grid_size in 2D"""
    indexing: Literal["ij", "xy"] = "xy"


T = TypeVar("T", bound=PosEmbeddingCfg)


class PosEmbedding(Generic[T], Module, ABC):
    def __init__(
        self,
        cfg: T,
        dim: int,
        grid_size: Sequence[int]
    ) -> None:
        super(PosEmbedding, self).__init__()
        self.cfg = cfg
        self.dim = dim
        self.num_spatial_dims = len(grid_size)
        self.num_grid_elem = prod(grid_size)
        self.register_buffer("grid_size", torch.tensor(grid_size), persistent=False)
        self.register_buffer("grid", self.get_grid(grid_size), persistent=False)

    def get_grid(
        self,
        grid_size: Sequence[int]
    ) -> Float[Tensor, "grid_volume spatial"] :
        """
        Absolute coordinate grid
        NOTE assumes grid_size to be [width, height] in 2D corresponding to xy coordinates
        """
        return torch.stack(
            torch.meshgrid(
                # *[torch.linspace(-(s-1)/2, (s-1)/2, s) for s in grid_size],
                *[torch.arange(s, dtype=torch.float) for s in grid_size],
                indexing=self.cfg.indexing
            ),
            dim=0
        ).flatten(1).T

    @abstractmethod
    def set_state(
        self,
        idx: Int64[Tensor, "*batch token"] | None = None,
        mask: Bool[Tensor, "*batch token"] | None = None,
        pos: Float[Tensor, "*batch token spatial"] | None = None
    ) -> None:
        pass

    @abstractmethod
    def modulate(
        self,
        x: Float[Tensor, "*batch token dim"],
    ) -> Float[Tensor, "*batch token dim"]:
        pass

    @abstractmethod
    def del_state(self) -> None:
        pass

    def forward(
        self,
        x: Float[Tensor, "*batch token dim"],
        idx: Int64[Tensor, "*batch token"] | None = None,
        mask: Bool[Tensor, "*batch token"] | None = None,
        pos: Float[Tensor, "*batch token spatial"] | None = None
    ) -> Float[Tensor, "*batch token dim"]:
        self.set_state(idx, mask, pos)
        out = self.modulate(x)
        self.del_state()
        return out
