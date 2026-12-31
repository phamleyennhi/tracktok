"""DINOv2-based discriminator for video GAN training.

Uses a pretrained DINOv2 model as a frozen (or fine-tunable) feature backbone,
with a learnable classification head on top. Video frames are processed
independently through DINOv2, then CLS tokens are aggregated temporally.

Input:  (B, C=3, T, H, W) video in [-1, 1]
Output: (B, 1) real/fake logits
"""
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import einops
from torch import Tensor

from src.model_wrapper.discriminator.discriminator import Discriminator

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


@dataclass
class DINOv2DiscriminatorCfg:
    name: Literal["dinov2_gan"]
    dino_model_name: str = "dinov2_vits14"
    dino_freeze: bool = True
    input_spatial_size: int = 256
    frame_num: int = 16


class DINOv2Discriminator(Discriminator[DINOv2DiscriminatorCfg]):
    """DINOv2-based video discriminator.

    Processes each frame through a pretrained DINOv2 ViT, extracts CLS tokens,
    mean-pools over time, and classifies with a small MLP head.
    """

    def __init__(self, cfg: DINOv2DiscriminatorCfg):
        super().__init__(cfg)

        self.frame_num = cfg.frame_num
        self.dino_freeze = cfg.dino_freeze

        # Load pretrained DINOv2
        self.dino = _load_torch_hub_local_first("facebookresearch/dinov2", cfg.dino_model_name)

        # Resolve hidden size from model name
        base_model = cfg.dino_model_name.replace("_reg", "")
        dino_hidden_sizes = {
            "dinov2_vits14": 384,
            "dinov2_vitb14": 768,
            "dinov2_vitl14": 1024,
            "dinov2_vitg14": 1536,
        }
        self.hidden_size = dino_hidden_sizes[base_model]

        # DINOv2 requires spatial dims divisible by 14
        self.dino_patch_size = 14
        self.dino_input_size = (cfg.input_spatial_size // self.dino_patch_size) * self.dino_patch_size

        # ImageNet normalisation buffers
        self.register_buffer("imagenet_mean", torch.tensor(IMAGENET_MEAN))
        self.register_buffer("imagenet_std", torch.tensor(IMAGENET_STD))

        # Freeze backbone if requested
        if self.dino_freeze:
            for param in self.dino.parameters():
                param.requires_grad = False
            self.dino.eval()

        # Classification head: LayerNorm → MLP → scalar logit
        self.temporal_norm = nn.LayerNorm(self.hidden_size)
        self.head = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, 1),
        )

        self._init_head()

    def _init_head(self):
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def trainable_modules(self) -> list[nn.Module]:
        """Only the head and temporal norm are trainable (DINOv2 is frozen)."""
        return [self.temporal_norm, self.head]

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep DINOv2 in eval mode when frozen (BN / dropout)
        if self.dino_freeze:
            self.dino.eval()
        return self

    def forward(self, x: Tensor) -> Tensor:
        b, c, t, h, w = x.shape

        # [-1, 1] → [0, 1]
        x = (x + 1) / 2

        # Resize to DINOv2-compatible spatial resolution
        if h != self.dino_input_size or w != self.dino_input_size:
            x = einops.rearrange(x, "b c t h w -> (b t) c h w")
            x = nn.functional.interpolate(
                x,
                size=(self.dino_input_size, self.dino_input_size),
                mode="bicubic",
                align_corners=False,
            )
            x = einops.rearrange(x, "(b t) c h w -> b c t h w", b=b, t=t)

        # ImageNet normalisation
        x = (x - self.imagenet_mean.reshape(1, 3, 1, 1, 1)) / self.imagenet_std.reshape(1, 3, 1, 1, 1)

        # Process each frame through DINOv2
        # Note: we do NOT use torch.no_grad() even when frozen — gradients must
        # flow through the backbone w.r.t. the *input* so that the generator
        # loss (g_loss) retains a grad_fn back to the generator's last layer.
        # The backbone weights themselves won't be updated because
        # requires_grad=False was set on them in __init__.
        frames = einops.rearrange(x, "b c t h w -> (b t) c h w")
        dino_out = self.dino.forward_features(frames)

        # Extract per-frame CLS tokens and aggregate temporally
        cls_tokens = dino_out["x_norm_clstoken"]  # (B*T, D)
        cls_tokens = einops.rearrange(cls_tokens, "(b t) d -> b t d", b=b, t=t)

        z = cls_tokens.mean(dim=1)  # (B, D)
        z = self.temporal_norm(z)

        return self.head(z)  # (B, 1)
