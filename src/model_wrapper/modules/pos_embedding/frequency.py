from collections.abc import Sequence
from dataclasses import dataclass

from einops import repeat
from jaxtyping import Bool, Float, Int64
import torch
from torch import Tensor

from . import register_pos_embedding
from .pos_embedding import PosEmbedding, PosEmbeddingCfg


@dataclass
class FrequencyPosEmbeddingCfg(PosEmbeddingCfg):
    max_period: int = 10_000


@register_pos_embedding("frequency", FrequencyPosEmbeddingCfg)
class FrequencyPosEmbedding(PosEmbedding[FrequencyPosEmbeddingCfg]):
    def __init__(
        self,
        cfg: FrequencyPosEmbeddingCfg,
        dim: int,
        grid_size: Sequence[int]
    ):
        super(FrequencyPosEmbedding, self).__init__(cfg, dim, grid_size)
        assert dim % (2 * self.num_spatial_dims) == 0
        self.emb_dim_factor = dim // (2 * self.num_spatial_dims) # split emb_dim over spatial dims and sin/cos
        # equivalent to np.linspace(..., endpoint=False)
        omega = torch.linspace(0, 1, self.emb_dim_factor+1)[:-1] # [emb_dim_factor]
        self.register_buffer("omega", 1. / self.cfg.max_period ** omega, persistent=False)
        self.register_buffer("grid_emb", self.embed(self.grid), persistent=False)
        self.register_buffer("emb", None, persistent=False)

    def embed(
        self,
        grid: Float[Tensor, "*batch spatial"]
    ) -> Float[Tensor, "*batch dim"]:
        # [..., num_spatial_dims, emb_dim_factor], outer product
        out = grid.unsqueeze(-1) * self.omega
        emb_sin = torch.sin(out)
        emb_cos = torch.cos(out)
        emb = torch.cat((emb_sin, emb_cos), dim=-1)
        emb = emb.flatten(-2)
        return emb

    def set_state(
        self,
        idx: Int64[Tensor, "*batch token"] | None = None,
        mask: Bool[Tensor, "*batch token"] | None = None,
        pos: Float[Tensor, "*batch token spatial"] | None = None
    ) -> None:
        emb = self.grid_emb if pos is None else self.embed(pos)
        if idx is not None:
            idx = repeat(idx, "... -> ... d", d=self.dim)
            emb = emb.expand_as(idx).gather(-2, idx)
        if mask is not None:
            emb = emb.expand(*mask.shape, -1)[mask]
        self.emb = emb

    def del_state(self) -> None:
        self.emb = None

    def modulate(
        self,
        x: Float[Tensor, "*batch token dim"],
    ) -> Float[Tensor, "*batch token dim"]:
        return x + self.emb
