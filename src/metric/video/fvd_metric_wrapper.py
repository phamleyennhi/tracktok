from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torchvision.transforms.functional as tvf
from torch import Tensor

from .. import Metric, MetricCfg, register_metric
from .preprocess_sample_video_mixin import (
    PreprocessSampleVideoMixin,
    PreprocessedSampleVideo,
)


@dataclass
class FVDCfg(MetricCfg):
    i3d_path: str | None = None
    feature_dim: int | None = None
    input_range: Literal["0_1", "minus1_1", "0_255"] = "0_1"
    resize: bool = True
    # Downsample each frame to (resize_to, resize_to) BEFORE feature extraction.
    # Replicates LARP's frame-prediction protocol, which resizes the decoded
    # 128x128 clips (pred and GT) to 64x64 before I3D -- the standard
    # Kinetics-600 frame-prediction benchmark resolution (predict_frames in
    # LARP/sample.py). None keeps the native resolution; note the I3D net still
    # internally resizes to 224x224 regardless (that is the `resize` flag).
    resize_to: int | None = None
    # Pad each clip to `pad_to_frames` frames BEFORE I3D (I3D rejects clips under
    # ~9 frames). Applied to pred AND target independently, so short generated and
    # real clips can share the same padded target length -- the padded generation-FVD
    # protocol from LARP/eval_ar_gfvd.py. None keeps the native frame count.
    pad_to_frames: int | None = None
    pad_mode: Literal["pad_last", "pad_edges"] = "pad_last"


@register_metric("fvd", FVDCfg)
class FVD(PreprocessSampleVideoMixin, Metric[FVDCfg, PreprocessedSampleVideo]):
    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    def __init__(self, cfg: FVDCfg) -> None:
        """Initialize the metric state and load the I3D TorchScript model."""
        super().__init__(cfg)
        i3d_path = self._resolve_i3d_path(cfg.i3d_path)
        i3d = torch.jit.load(str(i3d_path)).eval()
        # Store TorchScript module without registering it as a child module.
        # This avoids buffer conversion logic that is incompatible with ScriptModule.
        self.__dict__["_i3d"] = i3d
        self._i3d_device = torch.device("cpu")

        if cfg.feature_dim is None or cfg.feature_dim == 0:
            dummy_input = torch.randn(1, 3, 16, 224, 224)
            with torch.inference_mode():
                dummy_feats = i3d(dummy_input, resize=cfg.resize, return_features=True)
                d = dummy_feats.view(dummy_feats.size(0), -1).size(1)
            cfg.feature_dim = d
        else:
            d = cfg.feature_dim
        self.add_state(
            "real_sum",
            default=torch.zeros(d, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "real_cov",
            default=torch.zeros(d, d, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "real_n",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "fake_sum",
            default=torch.zeros(d, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "fake_cov",
            default=torch.zeros(d, d, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "fake_n",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    @staticmethod
    def _resolve_i3d_path(i3d_path: str | None) -> Path:
        """Resolve I3D path from config or local default next to this file."""
        if i3d_path is not None:
            path = Path(i3d_path).expanduser()
        else:
            path = Path(__file__).resolve().parent / "i3d_torchscript.pt"
        if not path.exists():
            raise ValueError(
                f"Could not find I3D model at {path}. Download the StyleGAN-V FVD detector:\n"
                f"  wget -O {path} 'https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1'"
            )
        return path

    def _ensure_i3d_device(self, x: Tensor) -> None:
        """Move I3D model to the tensor device if needed."""
        if self._i3d_device != x.device:
            self.__dict__["_i3d"] = self._i3d.to(x.device)
            self._i3d_device = x.device

    def _prepare_input(self, video_bfchw: Tensor) -> Tensor:
        """Validate and map B F C H W videos to B C F H W with correct value range."""
        if video_bfchw.ndim != 5:
            raise ValueError(
                f"Expected video tensor with shape [B, F, C, H, W], got {video_bfchw.shape}"
            )
        # B F C H W -> B C F H W
        x = video_bfchw.permute(0, 2, 1, 3, 4).contiguous()
        if self.cfg.input_range == "0_1":
            x = x * 2 - 1
        elif self.cfg.input_range == "0_255":
            x = x / 127.5 - 1
        return x

    def _maybe_resize(self, video_bfchw: Tensor) -> Tensor:
        """Downsample frames to ``cfg.resize_to`` before I3D (LARP FP protocol).

        Applied on [0, 1] pixels (matching LARP, which resizes the clamped
        decoded clip), bilinear + antialias like ``torchvision.transforms.Resize``.
        """
        size = self.cfg.resize_to
        if size is None:
            return video_bfchw
        b, f, c, h, w = video_bfchw.shape
        if h == size and w == size:
            return video_bfchw
        x = video_bfchw.reshape(b * f, c, h, w)
        x = tvf.resize(x, [size, size], antialias=True)
        return x.reshape(b, f, c, size, size)

    def _maybe_pad_frames(self, video_bfchw: Tensor) -> Tensor:
        """Pad (or truncate) B F C H W to ``cfg.pad_to_frames`` frames.

        ``pad_last`` repeats the final frame. ``pad_edges`` splits missing frames
        before and after the native clip; for 4->12, this yields first-frame hold x4,
        native 4 frames, final-frame hold x4. Longer clips are truncated.
        """
        n = self.cfg.pad_to_frames
        if n is None:
            return video_bfchw
        f = video_bfchw.shape[1]
        if f == n:
            return video_bfchw
        if f > n:
            return video_bfchw[:, :n]
        missing = n - f
        if self.cfg.pad_mode == "pad_last":
            pad = video_bfchw[:, -1:].repeat(1, missing, 1, 1, 1)
            return torch.cat([video_bfchw, pad], dim=1)
        if self.cfg.pad_mode == "pad_edges":
            prefix_frames = missing // 2
            suffix_frames = missing - prefix_frames
            pieces = []
            if prefix_frames > 0:
                pieces.append(video_bfchw[:, :1].repeat(1, prefix_frames, 1, 1, 1))
            pieces.append(video_bfchw)
            if suffix_frames > 0:
                pieces.append(video_bfchw[:, -1:].repeat(1, suffix_frames, 1, 1, 1))
            return torch.cat(pieces, dim=1)
        raise ValueError(f"Unknown FVD pad_mode: {self.cfg.pad_mode}")

    def _extract_features(self, video_bfchw: Tensor) -> Tensor:
        """Run I3D and return flattened features as float64 for stable stats."""
        with torch.inference_mode():
            video_bfchw = self._maybe_pad_frames(video_bfchw)
            video_bfchw = self._maybe_resize(video_bfchw)
            x = self._prepare_input(video_bfchw)
            self._ensure_i3d_device(x)
            try:
                feats = self._i3d(x, resize=self.cfg.resize, return_features=True)
            except TypeError as exc:
                raise RuntimeError(
                    "I3D model does not accept (resize=..., return_features=...). "
                    "Use a compatible torchscript or wrap the model."
                ) from exc
        feats = feats.view(feats.size(0), -1).to(dtype=torch.float64)
        return feats

    def _accumulate(self, feats: Tensor, which: Literal["real", "fake"]) -> None:
        """Accumulate sum, second moment, and count for real or fake features."""
        feats = feats.to(dtype=torch.float64) # dim [N, D]
        if self.real_sum.numel() != feats.size(1):
            raise RuntimeError(
                "FVD feature_dim mismatch: "
                f"state={self.real_sum.numel()} vs extracted={feats.size(1)}. "
                "Set fvd.feature_dim to match the I3D output or use a compatible I3D model."
            )
        s = feats.sum(dim=0) # dim [D]
        cov = feats.T @ feats # dim [D, D]
        n = feats.size(0) # scalar
        if which == "real":
            self.real_sum += s
            self.real_cov += cov
            self.real_n += n
        else:
            self.fake_sum += s
            self.fake_cov += cov
            self.fake_n += n

    def _update(self, p: PreprocessedSampleVideo) -> None:
        """Update running stats from a batch of predicted/target videos."""
        pred = p.get("pred")
        target = p.get("target")
        pred_mask = p.get("pred_mask")

        if pred is not None:
            if pred_mask is not None:
                pred = pred[pred_mask]
            if pred.size(0) > 0:
                self._accumulate(self._extract_features(pred), "fake")
        if target is not None and target.size(0) > 0:
            self._accumulate(self._extract_features(target), "real")

    @staticmethod
    def _symmetric_matrix_square_root(mat: Tensor, eps: float = 1e-10) -> Tensor:
        """Compute matrix square root using SVD (matches LARP exactly)."""
        u, s, v = torch.svd(mat)
        si = torch.where(s < eps, s, torch.sqrt(s))
        return torch.matmul(torch.matmul(u, torch.diag(si)), v.t())

    @staticmethod
    def _trace_sqrt_product(sigma: Tensor, sigma_v: Tensor, eps: float = 1e-10) -> Tensor:
        """Compute trace(sqrt(sigma^0.5 @ sigma_v @ sigma^0.5)) matching LARP."""
        sqrt_sigma = FVD._symmetric_matrix_square_root(sigma, eps)
        sqrt_a_sigmav_a = torch.matmul(sqrt_sigma, torch.matmul(sigma_v, sqrt_sigma))
        return torch.trace(FVD._symmetric_matrix_square_root(sqrt_a_sigmav_a, eps))

    def compute(self) -> Tensor:
        """Compute FVD from accumulated feature statistics (matching LARP)."""
        if self.real_n.item() == 0 or self.fake_n.item() == 0:
            return torch.zeros((), device=self.real_sum.device, dtype=self.real_sum.dtype)

        real_n = self.real_n.to(dtype=self.real_sum.dtype)
        fake_n = self.fake_n.to(dtype=self.fake_sum.dtype)

        mu_real = self.real_sum / real_n
        mu_fake = self.fake_sum / fake_n
        cov_real = self.real_cov / real_n - torch.outer(mu_real, mu_real)
        cov_fake = self.fake_cov / fake_n - torch.outer(mu_fake, mu_fake)

        # Mean term
        mean_term = torch.sum((mu_real - mu_fake) ** 2)

        # Trace term using LARP's exact formula
        sqrt_trace_component = self._trace_sqrt_product(cov_real, cov_fake)
        trace_term = torch.trace(cov_real + cov_fake) - 2.0 * sqrt_trace_component

        return trace_term + mean_term
