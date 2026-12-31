from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Optional, TypeVar

import numpy as np
import torch
from jaxtyping import Float, Int

from src.type_extensions import DiagonalGaussian

from torch import nn, Tensor

@dataclass
class EncoderOutput:
    latent_dist: DiagonalGaussian | None = None # latent distribution
    latent: Float[Tensor, "*batch n_token d_latent"] | None = None # sampled latent
    trajectory_id: Optional[Tensor] | None = None
    video_id: Optional[Tensor] | None = None

@dataclass
class AutoencoderCfg:
    stats_path: Path | None = None

T = TypeVar("T", bound=AutoencoderCfg)


class Autoencoder(nn.Module, ABC, Generic[T]):
    cfg: T

    def __init__(self, cfg: T, d_in: int = 3) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_in = d_in

        self.register_buffer("_latents_mean", None, persistent=False)
        self.register_buffer("_latents_std", None, persistent=False)

    @property
    def is_variational(self) -> bool:
        return True

    def _apply_cfg(self, cfg, exclude: tuple[str, ...] = ()):
        """Set attributes from dataclass config automatically."""
        for field in cfg.__dataclass_fields__:
            if field not in exclude:
                setattr(self, field, getattr(cfg, field))


    @abstractmethod
    def encode_deterministic(
        self,
        video: Float[Tensor, "batch d_in time height width"],
        traj_masks: Int[Tensor, "batch frame height width"] | None = None,
        **kwargs,
    ) -> EncoderOutput:
        pass

    def encoding_to_tensor(
        self,
        latent_dist: DiagonalGaussian,
    ) -> Float[Tensor, "*batch n_token one_or_two_times_d_latent"]:
        if self.is_variational:
            if latent_dist.logvar is None:
                raise ValueError(
                    "logvar must be provided if is_variational is True")
            return torch.cat([latent_dist.mean, latent_dist.logvar], dim=-1)
        return latent_dist.mean

    def tensor_to_encoding(
        self, tensor: Float[Tensor, "*batch n_token one_or_two_times_d_latent"]
    ) -> DiagonalGaussian:
        if self.is_variational:
            if tensor.size(-1) != 2 * self.d_latent:
                raise ValueError(
                    f"tensor must have size 2 * d_latent in the last dim, got {tensor.shape}"
                )
            return DiagonalGaussian(*tensor.chunk(2, dim=-1))
        if tensor.size(-1) != self.d_latent:
            raise ValueError(
                f"tensor must have size d_latent in the last dimension, got {tensor.shape}"
            )
        return DiagonalGaussian(tensor)

    def sample_latent(
        self,
        latent_dist: DiagonalGaussian,
        deterministic: bool = False,
        normalize: bool = True,
    ) -> Float[Tensor, "*batch n_token d_latent"]:
        if deterministic or not self.is_variational:
            latent = latent_dist.mean
        elif latent_dist.logvar is None:
            raise ValueError(
                "logvar must be provided if is_variational and not deterministic"
            )
        else:
            latent = latent_dist.mean + torch.randn_like(latent_dist.mean) * torch.exp(
                0.5 * latent_dist.logvar
            )
        if normalize:
            latent = self.normalize_latent(latent)
        return latent

    def encode(
        self,
        video: Float[Tensor, "batch d_in time height width"],
        deterministic: bool = False,
        normalize: bool = True,
        traj_masks: Int[Tensor, "batch frame height width"] | None = None,
        kmeans_deterministic: bool = False,
        **kwargs,
    ) -> EncoderOutput:
        encoder_output = self.encode_deterministic(
            video,
            traj_masks=traj_masks,
            kmeans_deterministic=kmeans_deterministic,
            **kwargs,
        )
        return EncoderOutput(
            latent_dist=encoder_output.latent_dist,
            latent=self.sample_latent(encoder_output.latent_dist, deterministic, normalize),
            trajectory_id=encoder_output.trajectory_id,
            video_id=encoder_output.video_id,
        )

    @property
    def latents_mean(self) -> Tensor | None:
        """Mean statistics for latent normalization. Override in subclasses for custom behavior."""
        return self._latents_mean

    @property
    def latents_std(self) -> Tensor | None:
        """Std statistics for latent normalization. Override in subclasses for custom behavior."""
        return self._latents_std

    @property
    def scaling_factor(self) -> float:
        """Scaling factor for latent normalization. Override in subclasses for custom behavior."""
        return 1.0

    def normalize_latent(
        self,
        latent: Float[Tensor, "*batch n_token d_latent"],
    ) -> Float[Tensor, "*batch n_token d_latent"]:
        """Normalize latents using loaded statistics if available."""
        if self.latents_mean is not None and self.latents_std is not None:
            # Use loaded statistics
            latents_mean = self.latents_mean.to(latent.device)
            latents_std = self.latents_std.to(latent.device)
            # Use scaling factor from property
            latent = (latent - latents_mean) * \
                self.scaling_factor / latents_std
        return latent

    def denormalize_latent(
        self,
        latent: Float[Tensor, "*batch n_token d_latent"],
    ) -> Float[Tensor, "*batch n_token d_latent"]:
        """Denormalize latents using loaded statistics if available."""
        if self.latents_mean is not None and self.latents_std is not None:
            # Use loaded statistics
            latents_mean = self.latents_mean.to(latent.device)
            latents_std = self.latents_std.to(latent.device)
            # Use scaling factor from property
            latent = latent * latents_std / self.scaling_factor + latents_mean
        return latent

    def decode(
        self,
        decoder_input: EncoderOutput,
        t: Float[Tensor, "batch"] | None = None,
        denormalize: bool = True,
    ) -> Float[Tensor, "batch d_in time height width"]:
        latent = decoder_input.latent
        if denormalize:
            latent = self.denormalize_latent(latent)
        return self._decode(EncoderOutput(
            latent_dist=decoder_input.latent_dist,
            latent=latent,
            trajectory_id=decoder_input.trajectory_id,
            video_id=decoder_input.video_id,
        ), t)

    @abstractmethod
    def _decode(
        self,
        encoder_output: EncoderOutput,
        t: Float[Tensor, "batch"] | None = None,
    ) -> Float[Tensor, "batch d_in time height width"]:
        pass

    def forward(
        self,
        video: Float[Tensor, "batch d_in time height width"],
        t: Float[Tensor, "batch"] | None = None,
        deterministic: bool = False,
        traj_masks: Int[Tensor, "batch frame height width"] | None = None,
        kmeans_deterministic: bool = False,
    ) -> Float[Tensor, "batch d_in time height width"]:
        # skip normalization if entire autoencoding is guaranteed
        encoder_output = self.encode(
            video,
            deterministic,
            normalize=False,
            traj_masks=traj_masks,
            kmeans_deterministic=kmeans_deterministic,
        )
        return self._decode(
            encoder_output,
            t
        )

    @property
    @abstractmethod
    def d_latent(self) -> int:
        pass

    def load_latent_statistics(self, stats_path: Path) -> None:
        """
        Load latent statistics from the given path for normalization purposes.
        Expects a .npz file containing 'mean' and 'std' arrays.

        Args:
            stats_path: Path to the .npz file containing latent statistics
        """
        if not stats_path.exists():
            raise FileNotFoundError(f"Statistics file not found: {stats_path}")

        # Load statistics from file
        stats = np.load(stats_path)

        if "mean" not in stats:
            raise KeyError(f"'mean' not found in statistics file {stats_path}")
        if "std" not in stats:
            raise KeyError(f"'std' not found in statistics file {stats_path}")

        mean = stats["mean"]  # Shape: [num_channels]
        std = stats["std"]  # Shape: [num_channels]

        # Validate shapes
        expected_channels = self.d_latent
        if mean.shape[0] != expected_channels:
            raise ValueError(
                f"Mean statistics has {mean.shape[0]} channels, but model expects {expected_channels}"
            )
        if std.shape[0] != expected_channels:
            raise ValueError(
                f"Std statistics has {std.shape[0]} channels, but model expects {expected_channels}"
            )

        # Check for reasonable values
        if np.any(std <= 0):
            raise ValueError(
                f"Standard deviation must be positive, got min std: {std.min()}"
            )

        if np.any(np.isnan(mean)) or np.any(np.isnan(std)):
            raise ValueError("Statistics contain NaN values")

        if np.any(np.isinf(mean)) or np.any(np.isinf(std)):
            raise ValueError("Statistics contain infinite values")

        # Convert to tensors and set buffers
        mean_tensor = torch.from_numpy(mean).float()
        std_tensor = torch.from_numpy(std).float()

        # Set the private buffers that won't be overwritten by checkpoint loading
        self._latents_mean = mean_tensor
        self._latents_std = std_tensor

        print(f"Loaded latent statistics from {stats_path}")
        print(f"  Mean range: [{mean.min():.6f}, {mean.max():.6f}]")
        print(f"  Std range: [{std.min():.6f}, {std.max():.6f}]")
