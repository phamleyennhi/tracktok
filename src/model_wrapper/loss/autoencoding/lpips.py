from dataclasses import dataclass

from jaxtyping import Float

from src.type_extensions import DiagonalGaussian
from torch import Tensor
import torch

import lpips

from . import AutoencodingLoss, AutoencodingLossCfg, register_loss


@dataclass
class LPIPSCfg(AutoencodingLossCfg):
    """LPIPS (Learned Perceptual Image Patch Similarity) loss configuration.

    Args:
        net: Network to use for feature extraction. Options: 'vgg', 'alex', 'squeeze'
        normalize: Whether to normalize input images to [-1, 1]
        chunk_size: Number of frames to process at once through VGG.
                    Reduces peak memory for video inputs. 0 = no chunking.
    """
    net: str = "vgg"  # 'vgg', 'alex', or 'squeeze'
    normalize: bool = True
    chunk_size: int = 0


@register_loss("lpips", LPIPSCfg)
class LPIPS(AutoencodingLoss[LPIPSCfg]):
    """LPIPS perceptual loss using pretrained networks.

    Uses lpips library (https://github.com/richzhang/PerceptualSimilarity).
    Measures perceptual similarity between images using deep features.
    """

    def __init__(self, cfg: LPIPSCfg):
        super().__init__(cfg)


        # Initialize LPIPS model
        self.lpips_model = lpips.LPIPS(
            net=cfg.net,
            verbose=False
        )

        # Freeze LPIPS model parameters
        for param in self.lpips_model.parameters():
            param.requires_grad = False

        self.normalize = cfg.normalize
        self.chunk_size = cfg.chunk_size
        self._device_initialized = False

    def unweighted_loss(
        self,
        target: Float[Tensor, "*batch"],
        pred: Float[Tensor, "*batch"],
        latent_dist: DiagonalGaussian | None = None,
        channel_dim: int = -1,
        global_step: int = 0,
        for_discriminator: bool = False,
    ) -> Float[Tensor, ""]:
        """Compute LPIPS perceptual loss.

        Args:
            target: Ground truth images/videos
            pred: Predicted images/videos
            latent_dist: Latent distribution (unused for LPIPS)
            channel_dim: Channel dimension (unused, assumes standard image format)

        Returns:
            Scalar LPIPS loss value
        """
        # Move LPIPS model to same device as input (only once)
        if not self._device_initialized:
            self.lpips_model = self.lpips_model.to(pred.device)
            self._device_initialized = True

        # Handle video tensors: (B, T, C, H, W) or (B, C, T, H, W)
        # Reshape to (B*T, C, H, W) for frame-wise LPIPS
        if pred.ndim == 5:
            # Assume (B, T, C, H, W) or (B, C, T, H, W)
            if pred.shape[2] == 3:  # (B, T, C, H, W)
                B, T, C, H, W = pred.shape
                pred = pred.reshape(B * T, C, H, W)
                target = target.reshape(B * T, C, H, W)
            else:  # (B, C, T, H, W)
                B, C, T, H, W = pred.shape
                pred = pred.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
                target = target.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)

        pred = pred.contiguous()
        target = target.contiguous()

        if self.chunk_size > 0 and pred.shape[0] > self.chunk_size:
            # Process in chunks to reduce peak memory
            losses = []
            for i in range(0, pred.shape[0], self.chunk_size):
                chunk_loss = self.lpips_model(
                    pred[i : i + self.chunk_size],
                    target[i : i + self.chunk_size],
                    normalize=self.normalize,
                )
                losses.append(chunk_loss)
            loss = torch.cat(losses, dim=0)
        else:
            loss = self.lpips_model(pred, target, normalize=self.normalize)

        # Return mean loss across batch
        return loss.mean()
