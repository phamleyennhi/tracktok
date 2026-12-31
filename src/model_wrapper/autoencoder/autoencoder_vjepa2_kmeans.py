"""V-JEPA feature extraction and TrackTok transformer encoder and decoder."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import einops

from jaxtyping import Float, Int
from torch import Tensor

from src.type_extensions import DiagonalGaussian
from .autoencoder import Autoencoder, AutoencoderCfg, EncoderOutput
from ..modules.larp_embed import (
    get_1d_sincos_pos_embed_from_grid,
    get_3d_sincos_pos_embed,
)
from ..modules.larp_transformer import TransformerEncoderParallel
from ..modules.output_layer import OutputLayer
from ..modules.diagonal_gaussian_dist import DiagonalGaussianDistribution as LatentDistribution

# ImageNet normalization statistics (V-JEPA2 uses same as ImageNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _load_torch_hub_local_first(repo: str, model_name: str):
    """Load torch hub models from local cache first, then fallback to remote."""
    torch_home = os.getenv("TORCH_HOME", os.path.expanduser("~/.cache/torch"))
    hub_dir = Path(torch_home) / "hub"
    repo_key = repo.replace("/", "_")
    local_candidates = [
        hub_dir / f"{repo_key}_main",
        hub_dir / f"{repo_key}_master",
        hub_dir / repo_key,
    ]

    for local_repo_dir in local_candidates:
        if not local_repo_dir.exists() or not (local_repo_dir / "hubconf.py").is_file():
            continue
        try:
            print(f"Loading torch hub model from local cache: {local_repo_dir}")
            return torch.hub.load(str(local_repo_dir), model_name, source="local")
        except Exception as exc:
            print(f"Local torch hub load failed from {local_repo_dir}: {exc}")

    print(f"Falling back to remote torch hub load for {repo}")
    return torch.hub.load(repo, model_name, force_reload=True)


@dataclass(kw_only=True)
class AutoencoderVJepa2KmeansCfg(AutoencoderCfg):
    bottleneck_norm: str | None = None
    bottleneck_dim: int = 16
    prior_model: Dict[str, Any] | None = None
    variational: bool = True  # by default, use VAE mode

    bottleneck_token_num: int = 1024
    input_size: int = 128
    frame_num: int = 16

    # V-JEPA2 specific configs
    vjepa_model_name: str = 'vjepa2_vit_large'  # input_size 256, patch_size 16, temporal_patch_size 2
    vjepa_freeze: bool = True

    vjepa_input_size: int = 256
    vjepa_patch_size: int = 16
    vjepa_temporal_patch_size: int = 2

    decoder_temporal_patch_size: int = 4
    decoder_patch_size: int = 8
    in_channels: int = 3
    out_channels: int = 3

    # Decoder configuration
    transformer_name: str = "transformer_encoder_parallel"
    encoder_name: Optional[str] = None
    decoder_name: Optional[str] = None
    latent_pe_scale_factor: int = 10000
    query_init_std: float = 0.02
    encoder_hidden_size: int = 768
    decoder_hidden_size: int = 768
    encoder_num_heads: int = 12
    decoder_num_heads: int = 12
    encoder_depth: int = 6
    decoder_depth: int = 6

    # Positional embedding options
    learned_encoder_patch_pe: bool = False
    learned_decoder_latent_pe: bool = False
    learned_decoder_patch_query_embed: bool = False

    use_encoder_patch_token_type_embed: bool = False
    use_decoder_latent_token_type_embed: bool = False
    use_decoder_patch_query_token_type_embed: bool = False

    # K-Means Seeded Perceiver (KMSP) config.
    kmeans_iters: int = 10  # more iters = better clusters, slightly more compute

    # Additional learnable parameters concatenated with K-means centroid queries.
    #
    # concatenate_dim='token':
    #   Appends num_additional_tokens free learnable tokens along the sequence dim.
    #   Query input to perceiver: (B, K + num_additional_tokens, D)
    #   projection_in input dim: encoder_hidden_size  (unchanged)
    #
    # concatenate_dim='channel':
    #   Appends num_additional_channels learnable channels along the feature dim.
    #   Query input to perceiver: (B, K, D + num_additional_channels)
    #   projection_in input dim: encoder_hidden_size + num_additional_channels
    #
    # concatenate_dim=None:
    #   No additional parameters, queries are purely K-means centroid seeded.
    concatenate_dim: Optional[str] = None   # options: None, 'token', 'channel'
    num_additional_tokens: int = 0          # used when concatenate_dim='token'
    num_additional_channels: int = 0        # used when concatenate_dim='channel'


# ============================================================================
#              LARP Autoencoder with V-JEPA2 encoder + KMSP
# ============================================================================
class AutoencoderVJepa2Kmeans(Autoencoder[AutoencoderVJepa2KmeansCfg]):
    """
    LARP-style Video Autoencoder with V-JEPA2 feature encoder.

    Uses K-Means Seeded Perceiver (KMSP): per-sample K-means centroids of V-JEPA2
    patch tokens initialize the perceiver queries, giving each query a semantically
    distinct, object-centric starting point before cross-attention.

    Optionally extends queries with additional learnable parameters:
      - 'token':   appends free learnable tokens along the sequence dimension
      - 'channel': appends learnable channels along the feature dimension,
                   with projection_in updated to accept the wider input
    """

    def __init__(self, cfg: AutoencoderVJepa2KmeansCfg, d_in: int = 3) -> None:
        super().__init__(cfg, d_in)
        self._apply_cfg(cfg)

        # Validate concatenate_dim config
        assert cfg.concatenate_dim in (None, 'token', 'channel'), (
            f"concatenate_dim must be None, 'token', or 'channel', got '{cfg.concatenate_dim}'."
        )
        if cfg.concatenate_dim == 'token':
            assert cfg.num_additional_tokens > 0, (
                "num_additional_tokens must be > 0 when concatenate_dim='token'."
            )
        if cfg.concatenate_dim == 'channel':
            assert cfg.num_additional_channels > 0, (
                "num_additional_channels must be > 0 when concatenate_dim='channel'."
            )

        # Load V-JEPA2 encoder
        self._build_vjepa_encoder()

        # Build encoder positional embeddings and query tokens
        self._build_encoder_pe_patch_embedder()
        self._build_encoder_latent_query_embedder()
        self.decoder_latent_len = cfg.bottleneck_token_num + cfg.num_additional_tokens if cfg.concatenate_dim == 'token' else cfg.bottleneck_token_num

        # Decoder token grid sizes
        assert cfg.input_size % cfg.decoder_patch_size == 0
        self.decoder_token_t = cfg.frame_num // cfg.decoder_temporal_patch_size
        self.decoder_token_h = self.decoder_token_w = cfg.input_size // cfg.decoder_patch_size
        self.recon_video_token_num = self.decoder_token_h * self.decoder_token_w * self.decoder_token_t

        # Decoder positional embeddings
        self._build_decoder_pe_latent_embedder()
        self._build_decoder_patch_query_embedder()

        # Projection and transformer encoder/decoder
        self.bottleneck_dim = cfg.bottleneck_dim
        self.encoder_name = cfg.encoder_name if cfg.encoder_name is not None else cfg.transformer_name
        self.decoder_name = cfg.decoder_name if cfg.decoder_name is not None else cfg.transformer_name
        self.projection_in = None
        self.projection_out = None
        self._build_encoder_decoder()

        # Final output layer
        self.final_layer = OutputLayer(
            cfg.decoder_hidden_size,
            cfg.decoder_temporal_patch_size,
            cfg.decoder_patch_size,
            cfg.out_channels,
        )

        self.initialize_weights()

    @property
    def is_variational(self):
        return self.cfg.variational

    @property
    def d_latent(self):
        return self.bottleneck_dim

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    # -----------------------------------------------------------------------
    #  V-JEPA2 encoder
    # -----------------------------------------------------------------------

    def _build_vjepa_encoder(self):
        """
        Load pretrained V-JEPA2 encoder.

        V-JEPA2 expects input (B, C, T, H, W) and returns patch tokens of shape
        (B, N_patches, D) where N_patches = (T/tp) * (H/p) * (W/p).
        """
        print(f"Loading V-JEPA2 model: {self.vjepa_model_name}")

        # V-JEPA 2.0: load from torch hub directly
        if "vjepa2_1" in self.vjepa_model_name:
            self.vjepa_encoder, _ = _load_torch_hub_local_first(
                "phamleyennhi/vjepa2", self.vjepa_model_name,
            )
        else:
            self.vjepa_encoder, _ = _load_torch_hub_local_first(
                'facebookresearch/vjepa2', self.vjepa_model_name,
            )

        vjepa_hidden_sizes = {
            "vjepa2_vit_large": 1024,
            "vjepa2_vit_huge": 1280,
            "vjepa2_vit_giant": 1536,
            "vjepa2_vit_giant_384": 1536,
            "vjepa2_1_vit_large_384": 1024,
            "vjepa2_1_vit_base_384": 768,
        }
        self.vjepa_hidden_size = vjepa_hidden_sizes.get(self.vjepa_model_name, 1024)

        # Compute number of patch tokens
        self.vjepa_token_t = self.frame_num // self.vjepa_temporal_patch_size
        self.vjepa_token_h = self.vjepa_token_w = self.vjepa_input_size // self.vjepa_patch_size
        self.num_vjepa_patch_tokens = self.vjepa_token_t * self.vjepa_token_h * self.vjepa_token_w

        # Project V-JEPA2 hidden size → encoder hidden size if they differ
        if self.vjepa_hidden_size != self.encoder_hidden_size:
            self.vjepa_input_proj = nn.Linear(self.vjepa_hidden_size, self.encoder_hidden_size)
        else:
            self.vjepa_input_proj = nn.Identity()

        # ImageNet normalization buffers
        self.register_buffer('imagenet_mean', torch.tensor(IMAGENET_MEAN))
        self.register_buffer('imagenet_std', torch.tensor(IMAGENET_STD))

        if self.vjepa_freeze:
            for param in self.vjepa_encoder.parameters():
                param.requires_grad = False
            self.vjepa_encoder.eval()
            print("V-JEPA2 encoder frozen (no gradients will be computed).")
        else:
            print(f"V-JEPA2 encoder unfrozen (will be fine-tuned) with hidden size {self.vjepa_hidden_size}.")


    def _encode_with_vjepa(self, x: Float[Tensor, "b c t h w"]) -> Float[Tensor, "b n d"]:
        """
        Encode a video clip with V-JEPA2.

        Args:
            x: (B, C, T, H, W) in [-1, 1]
        Returns:
            patch_tokens: (B, N_patches, encoder_hidden_size)
        """
        B, _, T, _, _ = x.shape

        # [-1, 1] → [0, 1]
        x_vjepa = (x + 1) / 2

        # Resize spatial dims to V-JEPA2 native resolution if needed
        if self.input_size != self.vjepa_input_size:
            x_vjepa = einops.rearrange(x_vjepa, "b c t h w -> (b t) c h w")
            x_vjepa = nn.functional.interpolate(
                x_vjepa,
                size=(self.vjepa_input_size, self.vjepa_input_size),
                mode="bicubic",
                align_corners=False,
            )
            x_vjepa = einops.rearrange(x_vjepa, "(b t) c h w -> b c t h w", b=B, t=T)

        # ImageNet normalization
        x_vjepa = (
            x_vjepa - self.imagenet_mean.reshape(1, 3, 1, 1, 1)
        ) / self.imagenet_std.reshape(1, 3, 1, 1, 1)

        # Run the frozen encoder without building autograd graph —
        # avoids DDP tracking 326M unused VJEPA params every backward.
        with torch.no_grad():
            patch_tokens = self.vjepa_encoder(x_vjepa)       # (B, N_patches, D_vjepa)
        return patch_tokens

    # -----------------------------------------------------------------------
    #  Encoder positional embeddings and query embedder
    # -----------------------------------------------------------------------

    def _build_encoder_pe_patch_embedder(self):
        """Positional embeddings for V-JEPA2 patch tokens fed into the perceiver."""
        if self.learned_encoder_patch_pe:
            self.encoder_h_embed = nn.Parameter(torch.zeros(
                1, 1, self.vjepa_token_h, 1, self.encoder_hidden_size), requires_grad=True)
            self.encoder_w_embed = nn.Parameter(torch.zeros(
                1, 1, 1, self.vjepa_token_w, self.encoder_hidden_size), requires_grad=True)
            self.encoder_t_embed = nn.Parameter(torch.zeros(
                1, self.vjepa_token_t, 1, 1, self.encoder_hidden_size), requires_grad=True)
            self.get_encoder_patch_pe_raw = lambda: (
                self.encoder_h_embed + self.encoder_w_embed + self.encoder_t_embed
            ).flatten(1, 3)  # (1, N_patches, D)
        else:
            self.register_buffer("encoder_patch_pe", torch.zeros(
                1, self.num_vjepa_patch_tokens, self.encoder_hidden_size), persistent=True)
            self.get_encoder_patch_pe_raw = lambda: self.encoder_patch_pe

        if self.use_encoder_patch_token_type_embed:
            self.encoder_patch_token_type_embed = nn.Parameter(torch.zeros(
                1, 1, self.encoder_hidden_size), requires_grad=True)
            self.get_encoder_patch_pe = lambda: (
                self.get_encoder_patch_pe_raw() + self.encoder_patch_token_type_embed
            )
        else:
            self.get_encoder_patch_pe = self.get_encoder_patch_pe_raw

    def _build_encoder_latent_query_embedder(self):
        """
        Build encoder latent query embeddings and additional learnable parameters.

        Additional learnable parameters (gated on concatenate_dim):
            'token':   additional_tokens   (1, num_additional_tokens, D)
                       appended token-wise  → q_emb shape (B, K+T, D)
            'channel': additional_channels (1, K, num_additional_channels)
                       appended channel-wise → q_emb shape (B, K, D+C)
                       projection_in must be built with D+C as input dim
        """

        # Additional learnable parameters
        if self.concatenate_dim == 'token':
            # (1, T, D) — free slots appended token-wise, broadcast over batch
            self.additional_tokens = nn.Parameter(
                torch.randn(1, self.num_additional_tokens, self.encoder_hidden_size) * 0.02,
                requires_grad=True,
            )
        elif self.concatenate_dim == 'channel':
            # (1, K, C) — extra channels appended to each centroid query, broadcast over batch
            self.additional_channels = nn.Parameter(
                torch.randn(1, self.bottleneck_token_num, self.num_additional_channels) * 0.02,
                requires_grad=True,
            )

    # -----------------------------------------------------------------------
    #  Decoder positional embeddings
    # -----------------------------------------------------------------------

    def _build_decoder_pe_latent_embedder(self):
        if self.learned_decoder_latent_pe:
            self.decoder_latent_pe = nn.Parameter(torch.zeros(
                1, self.decoder_latent_len, self.decoder_hidden_size), requires_grad=True)
        else:
            self.register_buffer("decoder_latent_pe", torch.zeros(
                1, self.decoder_latent_len, self.decoder_hidden_size), persistent=True)

        if self.use_decoder_latent_token_type_embed:
            self.decoder_latent_token_type_embed = nn.Parameter(
                torch.zeros(1, 1, self.decoder_hidden_size), requires_grad=True)
            self.get_decoder_latent_pe = lambda: self.decoder_latent_pe + self.decoder_latent_token_type_embed
        else:
            self.get_decoder_latent_pe = lambda: self.decoder_latent_pe

    def _build_decoder_patch_query_embedder(self):
        if self.learned_decoder_patch_query_embed:
            self.decoder_h_embed = nn.Parameter(torch.zeros(
                1, 1, self.decoder_token_h, 1, self.decoder_hidden_size), requires_grad=True)
            self.decoder_w_embed = nn.Parameter(torch.zeros(
                1, 1, 1, self.decoder_token_w, self.decoder_hidden_size), requires_grad=True)
            self.decoder_t_embed = nn.Parameter(torch.zeros(
                1, self.decoder_token_t, 1, 1, self.decoder_hidden_size), requires_grad=True)
            self.get_decoder_patch_query_embed_raw = lambda: (
                self.decoder_h_embed + self.decoder_w_embed + self.decoder_t_embed
            ).reshape(1, self.recon_video_token_num, self.decoder_hidden_size)
        else:
            self.register_buffer("decoder_patch_query_embed", torch.zeros(
                1, self.recon_video_token_num, self.decoder_hidden_size))
            self.get_decoder_patch_query_embed_raw = lambda: self.decoder_patch_query_embed

        if self.use_decoder_patch_query_token_type_embed:
            self.decoder_patch_query_token_type_embed = nn.Parameter(
                torch.zeros(1, 1, self.decoder_hidden_size), requires_grad=True)
            self.get_decoder_patch_query_embed = lambda: (
                self.get_decoder_patch_query_embed_raw() + self.decoder_patch_query_token_type_embed
            )
        else:
            self.get_decoder_patch_query_embed = self.get_decoder_patch_query_embed_raw

    # -----------------------------------------------------------------------
    #  Transformer encoder / decoder
    # -----------------------------------------------------------------------

    def _build_encoder_decoder(self):
        proj_dim = self.bottleneck_dim * 2

        self.encoder = TransformerEncoderParallel(
            dim=self.encoder_hidden_size,
            depth=self.encoder_depth,
            n_head=self.encoder_num_heads,
            head_dim=self.encoder_hidden_size // self.encoder_num_heads,
        )

        # For channel concatenation: project (D + num_additional_channels) → D
        # before the encoder so it always operates at encoder_hidden_size.
        # For token concatenation / None: no projection needed.
        if self.concatenate_dim == 'channel':
            self.channel_projection = nn.Linear(
                self.encoder_hidden_size + self.num_additional_channels,
                self.encoder_hidden_size,
            )
        self.projection_in = nn.Linear(self.encoder_hidden_size, proj_dim)

        self.projection_out = nn.Linear(self.bottleneck_dim, self.decoder_hidden_size)
        self.decoder = TransformerEncoderParallel(
            dim=self.decoder_hidden_size,
            depth=self.decoder_depth,
            n_head=self.decoder_num_heads,
            head_dim=self.decoder_hidden_size // self.decoder_num_heads,
        )

    def _build_norm_layer(self, norm_type):
        proj_dim = self.bottleneck_dim * 2
        token_nums = self.bottleneck_token_num
        if norm_type == 'bn_bn':
            return nn.SyncBatchNorm(proj_dim)
        elif norm_type == 'bn_b':
            return nn.SyncBatchNorm(proj_dim * token_nums)
        elif norm_type == 'ln_d':
            return nn.LayerNorm(proj_dim)
        elif norm_type == 'ln_nd':
            return nn.LayerNorm((token_nums, proj_dim))
        elif norm_type == 'ln_d_na':
            return nn.LayerNorm(proj_dim, elementwise_affine=False)
        else:
            raise ValueError(f"Normalization type {norm_type} not supported")

    # -----------------------------------------------------------------------
    #  Weight initialization
    # -----------------------------------------------------------------------

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        # Skip V-JEPA2 — its pretrained weights must not be overwritten
        for name, module in self.named_children():
            if name != 'vjepa_encoder':
                module.apply(_basic_init)

        # Encoder patch PE
        if self.learned_encoder_patch_pe:
            h_embed = get_1d_sincos_pos_embed_from_grid(self.encoder_hidden_size, np.arange(self.vjepa_token_h))
            w_embed = get_1d_sincos_pos_embed_from_grid(self.encoder_hidden_size, np.arange(self.vjepa_token_w))
            t_embed = get_1d_sincos_pos_embed_from_grid(self.encoder_hidden_size, np.arange(self.vjepa_token_t))
            self.encoder_h_embed.data.copy_(torch.from_numpy(h_embed).float().reshape_as(self.encoder_h_embed))
            self.encoder_w_embed.data.copy_(torch.from_numpy(w_embed).float().reshape_as(self.encoder_w_embed))
            self.encoder_t_embed.data.copy_(torch.from_numpy(t_embed).float().reshape_as(self.encoder_t_embed))
        else:
            encoder_pos_embed = get_3d_sincos_pos_embed(
                self.encoder_hidden_size, self.vjepa_token_h, self.vjepa_token_t)
            print("encoder_pos_embed shape:", encoder_pos_embed.shape)
            print("self.encoder_patch_pe shape:", self.encoder_patch_pe.shape)
            self.encoder_patch_pe.data.copy_(
                torch.from_numpy(encoder_pos_embed).float().reshape_as(self.encoder_patch_pe))

        # Additional learnable parameters: re-init to small Gaussian after xavier pass
        if self.concatenate_dim == 'token':
            nn.init.normal_(self.additional_tokens, mean=0.0, std=0.02)
        elif self.concatenate_dim == 'channel':
            nn.init.normal_(self.additional_channels, mean=0.0, std=0.02)

        # Decoder latent PE
        if self.learned_decoder_latent_pe:
            self.decoder_latent_pe.data.copy_(
                torch.randn(1, self.decoder_latent_len, self.decoder_hidden_size) * 0.02)
        else:
            decoder_token_embed = get_1d_sincos_pos_embed_from_grid(
                self.decoder_hidden_size, np.arange(self.decoder_latent_len), self.latent_pe_scale_factor)
            self.decoder_latent_pe.data.copy_(
                torch.from_numpy(decoder_token_embed).float().reshape(
                    1, self.decoder_latent_len, self.decoder_hidden_size))

        if self.use_decoder_latent_token_type_embed:
            self.decoder_latent_token_type_embed.data.copy_(
                torch.randn(1, 1, self.decoder_hidden_size) * 0.02)

        # Decoder patch query PE
        if self.learned_decoder_patch_query_embed:
            h_embed = get_1d_sincos_pos_embed_from_grid(self.decoder_hidden_size, np.arange(self.decoder_token_h))
            w_embed = get_1d_sincos_pos_embed_from_grid(self.decoder_hidden_size, np.arange(self.decoder_token_w))
            t_embed = get_1d_sincos_pos_embed_from_grid(self.decoder_hidden_size, np.arange(self.decoder_token_t))
            self.decoder_h_embed.data.copy_(torch.from_numpy(h_embed).float().reshape_as(self.decoder_h_embed))
            self.decoder_w_embed.data.copy_(torch.from_numpy(w_embed).float().reshape_as(self.decoder_w_embed))
            self.decoder_t_embed.data.copy_(torch.from_numpy(t_embed).float().reshape_as(self.decoder_t_embed))
        else:
            decoder_pos_embed = get_3d_sincos_pos_embed(
                self.decoder_hidden_size, self.decoder_token_h, self.decoder_token_t)
            self.decoder_patch_query_embed.data.copy_(
                torch.from_numpy(decoder_pos_embed).float().reshape_as(self.decoder_patch_query_embed))

        if self.use_decoder_patch_query_token_type_embed:
            self.decoder_patch_query_token_type_embed.data.copy_(
                torch.randn(1, 1, self.decoder_hidden_size) * 0.02)

        # Zero-out output layer
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def encode_deterministic(
        self,
        video: Float[Tensor, "batch d_in time height width"],
        traj_masks: Int[Tensor, "batch frame height width"] | None = None,
        **kwargs,
    ) -> EncoderOutput:
        z = self._encode(video, **kwargs)
        latent_dist = LatentDistribution(z, deterministic=(not self.is_variational))
        if self.is_variational:
            diagonal_gaussian = DiagonalGaussian(latent_dist.mean, latent_dist.logvar)
        else:
            diagonal_gaussian = DiagonalGaussian(latent_dist.mean, None)

        return EncoderOutput(
            latent_dist=diagonal_gaussian,
            latent=None,
            trajectory_id=None,
            video_id=None,
        )

    def unpatchify(self, x: Tensor) -> Float[Tensor, "b c t h w"]:
        """
        x: (B, N, temporal_patch_size * patch_size**2 * C)
        returns: (B, C, T, H, W)
        """
        c = self.out_channels
        pt = self.decoder_temporal_patch_size
        p = self.decoder_patch_size
        h = w = self.decoder_token_h
        t = self.decoder_token_t

        x = x.reshape(-1, t, h, w, pt, p, p, c)
        x = einops.rearrange(x, "b t h w pt p1 p2 c -> b c (t pt) (h p1) (w p2)")
        return x

    def _decode(
        self,
        encoder_output: EncoderOutput,
        t: Float[Tensor, "b"] | None = None,
    ) -> Float[Tensor, "b c t h w"]:
        latent = encoder_output.latent
        b = latent.size(0)
        z = self.projection_out(latent)
        z = z + self.get_decoder_latent_pe()
        decoder_pos_embed = self.get_decoder_patch_query_embed().expand(b, -1, -1)
        x = self.decoder(z, decoder_pos_embed)
        x = self.final_layer(x)
        x = self.unpatchify(x)
        return x
