"""
Adapted from: https://github.com/hywang66/LARP/blob/main/models/transformer.py
"""

from dataclasses import dataclass, field, fields
from typing import Optional

import torch
from jaxtyping import Bool, Float
from torch import nn, Tensor

from .vit_block import ViTBlock, ViTBlockCfg
from .attention import AttnMask, ScoreMod
from .pos_embedding import PosEmbedding


@dataclass
class TransformerEncoderParallelCfg:
    dim: int = 768
    depth: int = 12
    mlp_ratio: float = 4.0
    n_head: Optional[int] = None
    head_dim: Optional[int] = None
    vit_block: ViTBlockCfg = field(default_factory=ViTBlockCfg)


class TransformerEncoderParallel(nn.Module):
    """
    Concatenate [context, query] along tokens, run ViT blocks, return only the query.
    Shapes:
      context: [B, Nc, D], query: [B, Nq, D] -> out: [B, Nq, D]
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        mlp_ratio: float = 4.0,
        n_head: Optional[int] = None,
        head_dim: Optional[int] = None,
        vit_block: Optional[ViTBlockCfg] = None,
    ) -> None:
        super().__init__()
        self.is_encoder_decoder = True
        self.dim = dim
        self.depth = depth

        if vit_block is None:
            vit_block = ViTBlockCfg()

        # push simple overrides into the ViTBlock config
        if n_head is not None:
            vit_block.attention.num_heads = n_head
        if head_dim is not None:
            vit_block.attention.dim_head = head_dim
        if mlp_ratio is not None:
            vit_block.mlp_ratio = mlp_ratio

        self.blocks = nn.ModuleList(
            [ViTBlock.from_config(vit_block, dim=self.dim)
             for _ in range(self.depth)]
        )

    @classmethod
    def from_config(
        cls: type["TransformerEncoderParallel"],
        config: TransformerEncoderParallelCfg,
        **overrides,
    ) -> "TransformerEncoderParallel":
        cfg_dict = {f.name: getattr(config, f.name) for f in fields(config)}
        cfg_dict.update(overrides)
        return cls(**cfg_dict)

    def forward(
        self,
        context: Float[Tensor, "b nc d"],
        query:   Float[Tensor, "b nq d"],
        *,
        attn_mask: AttnMask | None = None,
        score_mod: ScoreMod | None = None,
        rel_pos_emb: PosEmbedding | None = None,
        cache_mask: Bool[Tensor, "..."] | None = None,
        use_cache: bool = False,
        update_cache: bool = False,
    ) -> Float[Tensor, "b nq d"]:
        _, _, d = context.shape
        nq = query.shape[1]
        if d != self.dim:
            raise ValueError(f"Expected embedding dim {self.dim}, got {d}")

        h = torch.cat([context, query], dim=1)  # [B, Nc+Nq, D]
        for vit_block in self.blocks:
            h = vit_block(
                h,
                attn_mask=attn_mask,
                score_mod=score_mod,
                rel_pos_emb=rel_pos_emb,
                cache_mask=cache_mask,
                use_cache=use_cache,
                update_cache=update_cache,
            )
        return h[:, -nq:, :]
