"""
AutoencoderVJepa2Kmeans with learnable positional encoding
interpolated at cluster centroid positions.

Two PE modes (set via pe_mode config):

  'trilinear':
      Average each centroid's assigned patch positions into one (t, h, w).
      Trilinear-interpolate from a 3D learnable PE grid -> (B, K, pe_dim).
      Concat with centroid -> project to D.

  'framewise_bilinear':
      Track per-frame mean (h, w) per centroid -> bilinear-interpolate
      per frame from the corresponding time-slice of the 3D PE grid.
      Flatten per-frame PEs -> (B, K, T_p * pe_dim).
      Concat with centroid -> project to D.

See autoencoder_vjepa2_kmeans.py for full base architecture documentation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from .autoencoder_vjepa2_kmeans import (
    AutoencoderVJepa2Kmeans,
    AutoencoderVJepa2KmeansCfg,
)


@dataclass(kw_only=True)
class AutoencoderVJepa2KmeansPECfg(AutoencoderVJepa2KmeansCfg):
    """Extra config for learnable centroid positional encoding."""
    pe_dim: int = 64                    # PE channels per interpolated position
    pe_mode: str = 'trilinear'          # 'trilinear' | 'framewise_bilinear' | 'none'


class AutoencoderVJepa2KmeansPE(AutoencoderVJepa2Kmeans):
    """
    AutoencoderVJepa2Kmeans + learnable PE interpolated at centroid positions.

    A 3D learnable PE grid (T, H, W) is sampled at each centroid's mean
    spatial position.  The resulting PE vector is concatenated with the
    centroid and projected back to encoder_hidden_size before entering
    the perceiver.

    pe_mode='trilinear':
        One mean (t,h,w) per centroid -> trilinear sample -> pe_dim channels.
    pe_mode='framewise_bilinear':
        Per-frame mean (h,w) per centroid -> bilinear sample per frame
        -> T_p * pe_dim channels.
    """

    def __init__(self, cfg: AutoencoderVJepa2KmeansPECfg, d_in: int = 3) -> None:
        super().__init__(cfg, d_in)
        assert cfg.pe_mode in ('trilinear', 'framewise_bilinear', 'none'), (
            "pe_mode must be 'trilinear', 'framewise_bilinear', or "
            f"'none', got '{cfg.pe_mode}'."
        )
        assert cfg.concatenate_dim is None, (
            "concatenate_dim must be None for PE variant — PE already acts as additional channels."
        )

        T_g, H_g, W_g = self.vjepa_token_t, self.vjepa_token_h, self.vjepa_token_w

        # 3D learnable PE grid
        self.pe_grid = nn.Parameter(torch.randn(1, cfg.pe_dim, T_g, H_g, W_g) * 0.02)

        # Projection: [raw_centroid || interpolated_PE] -> encoder_hidden_size
        # Centroids are in raw VJEPA space (D_vjepa), not projected encoder space.
        if cfg.pe_mode == 'trilinear':
            pe_cat_dim = cfg.pe_dim
        elif cfg.pe_mode == 'framewise_bilinear':
            pe_cat_dim = T_g * cfg.pe_dim
        else:
            pe_cat_dim = 0
        self.pe_projection = nn.Linear(
            self.vjepa_hidden_size + pe_cat_dim, cfg.encoder_hidden_size,
        )

        nn.init.xavier_uniform_(self.pe_projection.weight)
        nn.init.zeros_(self.pe_projection.bias)

    # ------------------------------------------------------------------
    #  PE interpolation
    # ------------------------------------------------------------------

    def _make_3d_coords(self, device, dtype):
        """Normalised (t, h, w) grid coordinates in [0, 1] -- shape (N, 3)."""
        t = torch.linspace(0, 1, self.vjepa_token_t, device=device, dtype=dtype)
        h = torch.linspace(0, 1, self.vjepa_token_h, device=device, dtype=dtype)
        w = torch.linspace(0, 1, self.vjepa_token_w, device=device, dtype=dtype)
        gt, gh, gw = torch.meshgrid(t, h, w, indexing='ij')
        return torch.stack([gt.reshape(-1), gh.reshape(-1), gw.reshape(-1)], dim=-1)

    def _trilinear_pe(
        self, one_hot: Tensor, counts: Tensor,
    ) -> Float[Tensor, "b k pe_dim"]:
        """Trilinear-interpolate PE at mean (t, h, w) per centroid."""
        B = one_hot.shape[0]
        coords = self._make_3d_coords(one_hot.device, one_hot.dtype)  # (N, 3)

        # Mean (t, h, w) per centroid: (B, K, 3)
        mean_pos = (one_hot.transpose(1, 2) @ coords) / counts.transpose(1, 2)

        # grid_sample expects (x=w, y=h, z=t) in [-1, 1], shape (B, K, 1, 1, 3)
        grid = torch.stack([mean_pos[..., 2], mean_pos[..., 1], mean_pos[..., 0]], dim=-1)
        grid = (2 * grid - 1).reshape(B, -1, 1, 1, 3)

        pe = F.grid_sample(
            self.pe_grid.expand(B, -1, -1, -1, -1), grid.float(),
            mode='bilinear', align_corners=True, padding_mode='border',
        )  # (B, pe_dim, K, 1, 1)
        return pe.flatten(2).permute(0, 2, 1)  # (B, K, pe_dim)

    def _framewise_bilinear_pe(
        self, one_hot: Tensor, counts: Tensor,
    ) -> Float[Tensor, "b k tpe"]:
        """
        Per-frame bilinear PE at mean (h, w) per centroid per frame.
        Returns (B, K, T_p * pe_dim).
        """
        B, _, K = one_hot.shape
        T_p = self.vjepa_token_t
        H_p, W_p = self.vjepa_token_h, self.vjepa_token_w
        pe_dim = self.pe_dim
        dev, dtype = one_hot.device, one_hot.dtype

        # 2D spatial coords: (S, 2) with S = H_p * W_p, values (h, w) in [0, 1]
        gh, gw = torch.meshgrid(
            torch.linspace(0, 1, H_p, device=dev, dtype=dtype),
            torch.linspace(0, 1, W_p, device=dev, dtype=dtype),
            indexing='ij',
        )
        coords_hw = torch.stack([gh.reshape(-1), gw.reshape(-1)], dim=-1)  # (S, 2)

        # Per-frame one_hot: (B, T_p, S, K)
        oh_f = one_hot.reshape(B, T_p, H_p * W_p, K)
        f_counts = oh_f.sum(dim=2)  # (B, T_p, K)

        # Per-frame mean (h, w): (B, T_p, K, 2)
        per_frame_pos = (
            oh_f.transpose(-1, -2) @ coords_hw
        ) / f_counts.clamp(min=1).unsqueeze(-1)

        # Mask for empty frame-cluster pairs: (B, T_p, K)
        empty = (f_counts == 0)

        # Vectorised bilinear sampling over B * T_p
        # PE grid slices: (T_p, pe_dim, H, W) repeated B times -> (B*T_p, pe_dim, H, W)
        pe_slices = self.pe_grid[0].permute(1, 0, 2, 3).repeat(B, 1, 1, 1)

        # Coords -> grid_sample format: (B*T_p, K, 1, 2) with (x=w, y=h) in [-1, 1]
        c = per_frame_pos.reshape(B * T_p, K, 2)
        grid = torch.stack([c[..., 1], c[..., 0]], dim=-1)
        grid = (2 * grid - 1).unsqueeze(2)

        pe = F.grid_sample(
            pe_slices, grid.float(),
            mode='bilinear', align_corners=True, padding_mode='border',
        )  # (B*T_p, pe_dim, K, 1)

        # Zero out PE for empty frame-cluster pairs (object not present)
        pe = pe.squeeze(-1).reshape(B, T_p, pe_dim, K)
        pe = pe * (~empty).unsqueeze(2).float()  # (B, T_p, pe_dim, K)

        # -> (B, K, T_p, pe_dim) -> (B, K, T_p*pe_dim)
        return (
            pe.permute(0, 3, 1, 2)
            .reshape(B, K, T_p * pe_dim)
        )
