"""
AutoencoderVJepa2KmeansMultiQueryPE with identities shared across clusters.

This keeps the no-RGB multi-query PE pipeline unchanged except for the query
identity design: instead of learning one identity per absolute query slot, the
model learns only ``queries_per_cluster`` identities and reuses them across all
clusters. Each identity therefore represents a subquery type, not a cluster-
specific slot.

Example (bottleneck_token_num=128, queries_per_cluster=4):
    K-means produces 32 centroids.
    Each centroid spawns 4 queries:
        query = [centroid || framewise PE || identity_i] -> project -> D_enc
    where identity_i (i = 0..3) is shared across all 32 clusters.

"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from . import register_autoencoder
from .autoencoder_vjepa2_kmeans_multi_query_pe import (
    AutoencoderVJepa2KmeansMultiQueryPE,
    AutoencoderVJepa2KmeansMultiQueryPECfg,
)


@dataclass(kw_only=True)
class AutoencoderVJepa2KmeansMultiQueryPESharedIdentityCfg(
    AutoencoderVJepa2KmeansMultiQueryPECfg,
):
    """Config for the shared-identity no-RGB multi-query PE variant."""


@register_autoencoder(
    "vjepa2_kmeans_multi_query_pe_shared_identity",
    AutoencoderVJepa2KmeansMultiQueryPESharedIdentityCfg,
)
class AutoencoderVJepa2KmeansMultiQueryPESharedIdentity(
    AutoencoderVJepa2KmeansMultiQueryPE,
):
    """
    No-RGB multi-query PE variant with identities shared across clusters.

    The original ``AutoencoderVJepa2KmeansMultiQueryPE`` assigns a different
    identity vector to every absolute query slot. This variant instead uses one
    identity vector per subquery type and tiles those identities across all
    clusters, so the centroid and interpolated PE remain the main cluster-
    specific signals.
    """

    def __init__(
        self,
        cfg: AutoencoderVJepa2KmeansMultiQueryPESharedIdentityCfg,
        d_in: int = 3,
    ) -> None:
        super().__init__(cfg, d_in)

        # Override the parent's globally unique identity table with identities
        # shared across clusters: one identity per subquery type.
        self.identity_tokens = nn.Parameter(
            torch.randn(1, self.queries_per_cluster, self.identity_dim) * 0.02,
        )

    def _encode(
        self,
        x: Float[Tensor, "b c t h w"],
        kmeans_deterministic: bool = False,
    ) -> Float[Tensor, "b n d2"]:
        """
        Encode with multi-query per cluster and shared subquery identities.

        This matches the parent no-RGB multi-query PE pipeline, except the
        identity embedding depends only on the within-cluster subquery index.
        """
        patch_tokens = self._encode_with_vjepa(x)  # (B, N, D_vjepa)
        B = patch_tokens.shape[0]

        centroids, one_hot, counts = self._kmeans_with_assignments(
            patch_tokens, kmeans_deterministic=kmeans_deterministic,
        )

        if self.pe_mode == "trilinear":
            pe = self._trilinear_pe(one_hot, counts)
        elif self.pe_mode == "framewise_bilinear":
            pe = self._framewise_bilinear_pe(one_hot, counts)
        else:
            pe = centroids.new_zeros(centroids.shape[0], centroids.shape[1], 0)

        centroids_exp = centroids.repeat_interleave(
            self.queries_per_cluster, dim=1,
        )
        pe_exp = pe.repeat_interleave(
            self.queries_per_cluster, dim=1,
        )

        identity = self.identity_tokens.unsqueeze(1).expand(
            B, self.num_clusters, self.queries_per_cluster, self.identity_dim,
        )
        identity = identity.reshape(
            B,
            self.num_clusters * self.queries_per_cluster,
            self.identity_dim,
        )

        q_emb = self.pe_projection(
            torch.cat([centroids_exp, pe_exp, identity], dim=-1),
        )

        context = self.vjepa_input_proj(patch_tokens)
        context = context + self.get_encoder_patch_pe()

        z = self.projection_in(self.encoder(context, q_emb))
        return z
