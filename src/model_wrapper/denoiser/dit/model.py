from dataclasses import dataclass, field, fields

from jaxtyping import Bool, Float, Int64
import torch
from torch import nn, Tensor

from .. import register_denoiser
from ..conditioning.token_conditioning import TokenConditioning, TokenConditioningCfg
from ..denoiser import Denoiser, DenoiserCfg
from ..embedding import Embedding
from ..utils import modulate
from .modules.dit_block import DiTBlock, DiTBlockCfg
from src.model_wrapper.modules.norm.zero import get_norm_0d, Norm0dCfg
from src.model_wrapper.modules.pos_embedding import (
    get_pos_embedding,
    FrequencyPosEmbeddingCfg,
    PosEmbeddingCfg,
)


class FinalLayer(nn.Module):
    """
    The final layer of DiT, matching reference LightningDiT/SiT/DiT.
    Applies norm → adaLN modulation (shift+scale) → linear projection.
    """

    def __init__(self, d_hid: int, d_out: int, c_dim: int, norm_layer: Norm0dCfg) -> None:
        super().__init__()
        self.norm_final = get_norm_0d(norm_layer, d_hid)
        self.linear = nn.Linear(d_hid, d_out)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(c_dim, 2 * d_hid, bias=True),
        )

    def forward(
        self,
        x: Float[Tensor, "batch num_tokens d_hid"],
        c: Float[Tensor, "batch 1 c_dim"],
    ) -> Float[Tensor, "batch num_tokens d_out"]:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


@dataclass
class DiTCfg:
    block: DiTBlockCfg
    d_hid: int
    depth: int
    pos_embedding: PosEmbeddingCfg = field(
        default_factory=FrequencyPosEmbeddingCfg)
    rel_pos_embedding: PosEmbeddingCfg | None = None

class DiT(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_tokens: int,
        t_emb: Embedding,
        block: DiTBlockCfg,
        d_hid: int,
        depth: int,
        pos_embedding: PosEmbeddingCfg | None = None,
        rel_pos_embedding: PosEmbeddingCfg | None = None
    ) -> None:
        if pos_embedding is None:
            pos_embedding = FrequencyPosEmbeddingCfg()
        super(DiT, self).__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.num_tokens = num_tokens
        self.t_emb = t_emb
        self.d_hid = d_hid

        self.input_proj = nn.Linear(d_in, d_hid)
        self.final_layer = FinalLayer(d_hid, d_out, t_emb.d_out, block.norm_layer)

        self.pos_emb = get_pos_embedding(pos_embedding, d_hid, (num_tokens,))

        self.blocks = nn.ModuleList([DiTBlock.from_config(
            block, d_hid, t_emb.d_out) for _ in range(depth)])
        first_block: DiTBlock = self.blocks[0]
        self.num_heads = first_block.attn.heads

        self.rel_pos_emb = get_pos_embedding(
            rel_pos_embedding, first_block.attn.dim_head, (num_tokens,)
        ) if rel_pos_embedding is not None else None

    @classmethod
    def from_config(
        cls: type["DiT"],
        config: DiTCfg,
        d_in: int,
        d_out: int,
        num_tokens: int,
        t_emb: Embedding
    ) -> "DiT":
        return cls(d_in, d_out, num_tokens, t_emb, **{f.name: getattr(config, f.name) for f in fields(config)})

    def init_weights(self) -> None:
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Zero-out adaLN modulation layers in DiT blocks:
        block: DiTBlock
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out final layer (adaLN modulation + linear):
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(
        self,
        x: Float[Tensor, "batch num_tokens d_in"],
        t: Float[Tensor, "batch"],
        c_emb: Float[Tensor, "#batch d_c"] | None = None,  # class embedding
        sampling_step: int | None = None
    ) -> Float[Tensor, "batch num_tokens d_out"]:

        t_emb = self.t_emb(t.unsqueeze(1))  # [B, 1, d_t]
        if c_emb is not None:
            t_emb = t_emb + c_emb.unsqueeze(1)
        x = self.input_proj(x) # [B, num_tokens, d_hid]
        x = self.pos_emb(x)

        if self.rel_pos_emb is not None:
            self.rel_pos_emb.set_state()
        try:
            block: DiTBlock
            for block in self.blocks:
                x = block(x, t_emb, rel_pos_emb=self.rel_pos_emb)
        finally:
            if self.rel_pos_emb is not None:
                self.rel_pos_emb.del_state()

        x = self.final_layer(x, t_emb) # [B, num_tokens, d_out]
        return x


@dataclass
class DiTDenoiserCfg(DenoiserCfg, DiTCfg):
    pass


@register_denoiser("dit", DiTDenoiserCfg)
class DiTDenoiser(Denoiser[DiTDenoiserCfg]):
    def __init__(
        self,
        cfg: DiTDenoiserCfg,
        d_in: int,
        d_out: int,
        num_tokens: int,
        num_classes: int | None = None,
    ) -> None:
        super(DiTDenoiser, self).__init__(
            cfg, d_in, d_out, num_tokens, num_classes
        )
        dit_cfg = DiTCfg(
            block=cfg.block,
            d_hid=cfg.d_hid,
            depth=cfg.depth,
            pos_embedding=cfg.pos_embedding,
            rel_pos_embedding=cfg.rel_pos_embedding,
        )
        self.model = DiT.from_config(
            dit_cfg, d_in, d_out, num_tokens, self.time_embedding)

    @property
    def d_c(self) -> int:
        return self.cfg.d_hid

    def init_weights(self):
        super(DiTDenoiser, self).init_weights()
        # Initialize timestep embedding MLP:
        nn.init.normal_(self.time_embedding.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embedding.mlp[2].weight, std=0.02)
        self.model.init_weights()

    def forward(
        self,
        x: Float[Tensor, "batch num_tokens d_in"],
        t: Float[Tensor, "batch"], # noise level
        frame_rate: Float[Tensor, "batch"],
        label: Int64[Tensor, "batch"] | None = None,
        label_drop_mask: Bool[Tensor, "batch"] | None = None,
        sample: bool = False,
        sampling_step: int | None = None
    ) -> Float[Tensor, "batch num_tokens d_out"]:
        """
        Arguments:
            x: Input samples
            t: Timesteps
        """
        batch_size = x.shape[0]
        c_emb = self.embed_conditioning(label, label_drop_mask)

        if c_emb is not None:
            c_emb = c_emb.expand(batch_size, *c_emb.shape[1:])
        out: Tensor = self.model(
            x, t, c_emb, sampling_step=sampling_step
        )
        return out


class DiTFP(DiT):
    """DiT for frame prediction with in-context (prefix) conditioning.

    The condition is a sequence of ``num_cond_tokens`` *clean* latent tokens (the
    encoded conditioning frames). They are projected and prepended to the
    ``num_target_tokens`` *noisy* target tokens, so the transformer runs over a
    ``num_cond_tokens + num_target_tokens`` sequence. A learned per-segment
    embedding distinguishes condition from target; the absolute positional
    embedding spans the full concatenated length. Only the target slice is
    returned (and hence supervised).
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_target_tokens: int,
        num_cond_tokens: int,
        t_emb: Embedding,
        block: DiTBlockCfg,
        d_hid: int,
        depth: int,
        pos_embedding: PosEmbeddingCfg | None = None,
        rel_pos_embedding: PosEmbeddingCfg | None = None,
    ) -> None:
        super(DiTFP, self).__init__(
            d_in,
            d_out,
            num_target_tokens + num_cond_tokens,  # pos-emb spans cond + target
            t_emb,
            block,
            d_hid,
            depth,
            pos_embedding,
            rel_pos_embedding,
        )
        self.num_target_tokens = num_target_tokens
        self.num_cond_tokens = num_cond_tokens
        # [0] -> condition segment, [1] -> target segment
        self.segment_emb = nn.Parameter(torch.zeros(2, d_hid))

    def init_weights(self) -> None:
        super(DiTFP, self).init_weights()
        nn.init.normal_(self.segment_emb, std=0.02)

    def forward(
        self,
        x: Float[Tensor, "batch num_target_tokens d_in"],  # noisy target
        t: Float[Tensor, "batch"],
        cond: Float[Tensor, "batch num_cond_tokens d_in"],  # clean condition
        c_emb: Float[Tensor, "#batch d_c"] | None = None,
        sampling_step: int | None = None,
    ) -> Float[Tensor, "batch num_target_tokens d_out"]:
        t_emb = self.t_emb(t.unsqueeze(1))  # [B, 1, d_t]
        if c_emb is not None:
            t_emb = t_emb + c_emb.unsqueeze(1)

        h_cond = self.input_proj(cond) + self.segment_emb[0]
        h_tgt = self.input_proj(x) + self.segment_emb[1]
        h = torch.cat([h_cond, h_tgt], dim=1)  # [B, Nc + Nt, d_hid]
        h = self.pos_emb(h)

        if self.rel_pos_emb is not None:
            self.rel_pos_emb.set_state()
        try:
            block: DiTBlock
            for block in self.blocks:
                h = block(h, t_emb, rel_pos_emb=self.rel_pos_emb)
        finally:
            if self.rel_pos_emb is not None:
                self.rel_pos_emb.del_state()

        h = h[:, self.num_cond_tokens:]  # keep target slice only
        out = self.final_layer(h, t_emb)  # [B, Nt, d_out]
        return out


@dataclass
class DiTFramePredictionDenoiserCfg(DenoiserCfg, DiTCfg):
    # Number of conditioning tokens. Defaults to the target token count
    # (the conditioning clip is encoded by the same autoencoder).
    num_cond_tokens: int | None = None


@register_denoiser("dit_fp", DiTFramePredictionDenoiserCfg)
class DiTFramePredictionDenoiser(Denoiser[DiTFramePredictionDenoiserCfg]):
    def __init__(
        self,
        cfg: DiTFramePredictionDenoiserCfg,
        d_in: int,
        d_out: int,
        num_tokens: int,
        num_classes: int | None = None,
    ) -> None:
        super(DiTFramePredictionDenoiser, self).__init__(
            cfg, d_in, d_out, num_tokens, num_classes
        )
        num_cond_tokens = (
            cfg.num_cond_tokens if cfg.num_cond_tokens is not None else num_tokens
        )
        self.num_target_tokens = num_tokens
        self.num_cond_tokens = num_cond_tokens
        self.model = DiTFP(
            d_in,
            d_out,
            num_tokens,
            num_cond_tokens,
            self.time_embedding,
            block=cfg.block,
            d_hid=cfg.d_hid,
            depth=cfg.depth,
            pos_embedding=cfg.pos_embedding,
            rel_pos_embedding=cfg.rel_pos_embedding,
        )
        # Conditioning module owning the learned null + drop->null substitution,
        # mirroring how DiTDenoiser delegates to `class_embedding` (Parameters).
        self.cond_embedding = TokenConditioning(
            TokenConditioningCfg(), num_cond_tokens, d_in
        )

    @property
    def d_c(self) -> int:
        return self.cfg.d_hid

    def init_weights(self):
        super(DiTFramePredictionDenoiser, self).init_weights()
        # Initialize timestep embedding MLP:
        nn.init.normal_(self.time_embedding.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embedding.mlp[2].weight, std=0.02)
        self.model.init_weights()
        self.cond_embedding.init_weights()

    def forward(
        self,
        x: Float[Tensor, "batch num_target_tokens d_in"],
        t: Float[Tensor, "batch"],  # noise level
        frame_rate: Float[Tensor, "batch"],
        cond: Float[Tensor, "batch num_cond_tokens d_in"] | None = None,
        cond_drop_mask: Bool[Tensor, "batch"] | None = None,
        sample: bool = False,
        sampling_step: int | None = None,
    ) -> Float[Tensor, "batch num_target_tokens d_out"]:
        assert cond is not None, "DiTFramePredictionDenoiser requires `cond` tokens"
        # Delegate null/drop handling to the conditioning module (see TokenConditioning).
        cond = self.cond_embedding(cond, cond_drop_mask)
        out: Tensor = self.model(x, t, cond, sampling_step=sampling_step)
        return out
