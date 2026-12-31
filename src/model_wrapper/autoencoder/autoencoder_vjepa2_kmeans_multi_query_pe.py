"""Construct per-cluster queries from V-JEPA features and positional encodings."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from .autoencoder_vjepa2_kmeans_pe import (
    AutoencoderVJepa2KmeansPE,
    AutoencoderVJepa2KmeansPECfg,
)


@dataclass(kw_only=True)
class AutoencoderVJepa2KmeansMultiQueryPECfg(AutoencoderVJepa2KmeansPECfg):
    """Config for multi-query-per-cluster variant (no RGB)."""
    queries_per_cluster: int = 4   # how many queries share one centroid
    identity_dim: int = 32         # learnable identity channels per query


class AutoencoderVJepa2KmeansMultiQueryPE(AutoencoderVJepa2KmeansPE):
    """
    Multi-query extension of AutoencoderVJepa2KmeansPE (no RGB).

    K-means runs with ``num_clusters = bottleneck_token_num // queries_per_cluster``
    centroids. Each centroid is replicated ``queries_per_cluster`` times, and
    each replica receives a unique learnable identity vector before projection
    into the perceiver query space.

    Context is V-JEPA2 features only — no RGB patchification or fusion.
    """

    def __init__(
        self,
        cfg: AutoencoderVJepa2KmeansMultiQueryPECfg,
        d_in: int = 3,
    ) -> None:
        super().__init__(cfg, d_in)

        assert cfg.bottleneck_token_num % cfg.queries_per_cluster == 0, (
            f"bottleneck_token_num ({cfg.bottleneck_token_num}) must be "
            f"divisible by queries_per_cluster ({cfg.queries_per_cluster})."
        )

        self.num_clusters = cfg.bottleneck_token_num // cfg.queries_per_cluster
        self.queries_per_cluster = cfg.queries_per_cluster
        self.identity_dim = cfg.identity_dim

        # Learnable identity tokens — one per query, unique across all queries.
        # Shape: (1, bottleneck_token_num, identity_dim)
        self.identity_tokens = nn.Parameter(
            torch.randn(1, cfg.bottleneck_token_num, cfg.identity_dim) * 0.02,
        )

        # Override pe_projection to accept the extra identity channels.
        # Input: [centroid (D_vjepa) || PE (pe_cat_dim) || identity (identity_dim)]
        T_g = self.vjepa_token_t
        if cfg.pe_mode == 'trilinear':
            pe_cat_dim = cfg.pe_dim
        elif cfg.pe_mode == 'framewise_bilinear':
            pe_cat_dim = T_g * cfg.pe_dim
        else:
            pe_cat_dim = 0
        self.pe_projection = nn.Linear(
            self.vjepa_hidden_size + pe_cat_dim + cfg.identity_dim,
            cfg.encoder_hidden_size,
        )
        nn.init.xavier_uniform_(self.pe_projection.weight)
        nn.init.zeros_(self.pe_projection.bias)

    # ------------------------------------------------------------------
    #  K-Means with fewer clusters
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _kmeans_with_assignments(
        self,
        patch_tokens: Float[Tensor, "b n d"],
        kmeans_deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        K-means++ with ``num_clusters`` centroids (not ``bottleneck_token_num``).

        Returns:
            centroids: (B, num_clusters, D)
            one_hot:   (B, N, num_clusters)
            counts:    (B, 1, num_clusters)
        Sorted by descending cluster size.
        """
        patch_tokens = patch_tokens.float()
        B, N, _ = patch_tokens.shape
        K = self.num_clusters
        dev = patch_tokens.device

        # K-means++ init
        devices = [patch_tokens.device] if patch_tokens.is_cuda else []
        with torch.random.fork_rng(devices=devices, enabled=kmeans_deterministic):
            if kmeans_deterministic:
                torch.manual_seed(0)

            idx0 = torch.randint(0, N, (B,), device=dev)
            centroids = patch_tokens[torch.arange(B, device=dev), idx0].unsqueeze(1)
            uniform = torch.ones(B, N, device=dev, dtype=patch_tokens.dtype) / N

            for k in range(1, K):
                dists = torch.cdist(patch_tokens, centroids)
                min_dists_sq = dists.min(dim=2).values ** 2
                min_dists_sq = torch.nan_to_num(
                    min_dists_sq, nan=0.0, posinf=0.0, neginf=0.0,
                )
                d2_sum = min_dists_sq.sum(dim=1, keepdim=True)
                probs = torch.where(
                    d2_sum > 1e-8,
                    min_dists_sq / d2_sum.clamp(min=1e-8),
                    uniform,
                )
                next_idx = torch.multinomial(probs, num_samples=1).squeeze(1)
                next_centroid = patch_tokens[
                    torch.arange(B, device=dev), next_idx
                ]
                centroids = torch.cat(
                    [centroids, next_centroid.unsqueeze(1)], dim=1,
                )

        # Lloyd iterations
        for _ in range(self.kmeans_iters):
            assignments = torch.cdist(patch_tokens, centroids).argmin(dim=2)
            one_hot = torch.zeros(
                B, N, K, device=dev, dtype=patch_tokens.dtype,
            )
            one_hot.scatter_(2, assignments.unsqueeze(2), 1)
            counts = one_hot.sum(dim=1, keepdim=True).clamp(min=1)
            centroids = (
                one_hot.transpose(1, 2) @ patch_tokens
            ) / counts.transpose(1, 2)

        # Sort by descending cluster size
        sort_idx = counts.squeeze(1).argsort(dim=1, descending=True)
        bi = torch.arange(B, device=dev).unsqueeze(1)
        centroids = centroids[bi, sort_idx]
        one_hot = one_hot.gather(
            2, sort_idx.unsqueeze(1).expand_as(one_hot),
        )
        counts = counts.gather(2, sort_idx.unsqueeze(1))
        return centroids, one_hot, counts
