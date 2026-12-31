"""
Video Kinetics-600 and Ucf101 dataset implementation.
"""
from . import register_dataset
from .video_utils import VideoTransform, read_video_with_retry
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Any, NotRequired

import hashlib
import os
import decord
import pandas as pd
import numpy as np
import torch.nn.functional as F

from torch import Tensor
from jaxtyping import Float, Int64

from src.type_extensions import ConditioningCfg, Split, Modality, VideoPreprocessingFPS, BatchedExample
from .uncompressed_dataset import UncompressedDataset, UncompressedDatasetCfg
from .dataset import UnbatchedDataExample, BatchedDataExample

decord.bridge.set_bridge('torch')  # Use PyTorch tensors


class UnbatchedVideoExample(UnbatchedDataExample):
    scene_name: str
    index: int
    frame_rate: float
    path: str
    action: str
    label: int
    video: Float[Tensor, "frame channel height width"]
    text: NotRequired[str]  # conditioning


class BatchedVideoExample(BatchedDataExample):
    scene_name: list[str]
    index: Int64[Tensor, "batch"]
    frame_rate: Float[Tensor, "batch"]
    path: list[str]
    action: list[str]
    label: list[int]
    video: Float[Tensor, "batch frame channel height width"]
    text: NotRequired[list[str]]  # conditioning


@dataclass(kw_only=True)
class VideoDatasetCfg(UncompressedDatasetCfg):
    """Configuration for combination of Kinetics-600 and UCF-101 datasets."""

    root: Path = Path("data/") # default root path for datasets
    frame_step_size: int = 1
    frame_rate: float = VideoPreprocessingFPS
    modalities: list[Modality] | None = field(
        default_factory=lambda: ["video"])

    num_frames: int = 16
    frame_rate_type: Literal['native', 'uniform'] = 'native'
    eval_clip_sampling: Literal['middle', 'seeded_random'] = 'seeded_random'
    eval_seed: int = 1234

    cls_vid_num: str = '-1_-1'  # use all classes and videos
    cache_videos: bool = False  # Whether to cache videos in memory

    crop_size: int
    scale: float | int = 1.0
    aspect_ratio: float | int = 1.0
    rand_flip: Literal["no", "yes"] = "yes"
    rand_augment: Literal["no", "light", "heavy"] = "no"
    augment: Any = None  # To be set based on rand_augment

    output_format: str = "TCHW"  # Output video format: 'TCHW' or 'CTHW'
    datasets: list[str] = field(default_factory=lambda: ["kinetics-dataset/k600", "ucf101-dataset"]) # use both for training


@register_dataset("video_dataset", VideoDatasetCfg)
class VideoDataset(
    UncompressedDataset[
        VideoDatasetCfg,
        UnbatchedVideoExample,
        BatchedVideoExample,
    ]
):
    """
    Video dataset combining Kinetics-600 and Ucf101 datasets.

    Expected Kinetics-600 directory structure:
        root/
            train/
                video1.mp4
                video2.mp4
                ...
            val/
                ...
            annotations/
                train.csv
                val.csv
    Expected Ucf101 directory structure:
        root/
            class1/
                video1.mp4
                video2.mp4
                ...
        annotations/
            train.csv
            val.csv

    CSV format:
        id, path, action, label
        1,data/k600/train/tXfO7t6FOMQ_000565_000575.[mp4, avi],abseiling,0
        downloaded from https://github.com/hywang66/LARP/tree/main/data/metadata
    """

    def __init__(self,
                 cfg: VideoDatasetCfg,
                 conditioning_cfg: ConditioningCfg,
                 modalities: list[Modality],
                 split: Split,
                 deterministic: bool = False,) -> None:

        self.cfg = cfg

        # Load annotations
        self.split = split
        self.annotations = self._load_annotations()

        super().__init__(
            cfg, conditioning_cfg, modalities, split, deterministic)

        # Set up transforms
        self._setup_transforms()

        # Video cache
        self.video_cache = {} if cfg.cache_videos else None

    @property
    def loaded_resolution(self) -> tuple[int, int]:
        """Resolution of loaded videos."""
        return (self.cfg.crop_size, self.cfg.crop_size)

    def _load_annotations(self) -> pd.DataFrame:
        """
        Load annotations from CSV file.

        Expected CSV
        """
        annotations = pd.DataFrame()
        for dataset_name in self.cfg.datasets:
            annotation_path = Path(self.cfg.root / dataset_name / "annotations"/ f"{self.split}.csv")
            single_dataset_annotations = pd.read_csv(annotation_path)
            annotations = pd.concat([annotations, single_dataset_annotations], ignore_index=True)

        return annotations

    def _setup_transforms(self):
        """Set up video transforms based on split."""

        if self.split == "train":
            self.video_transform = VideoTransform(crop_size=self.cfg.crop_size, scale=self.cfg.scale,
                                                  ratio=self.cfg.aspect_ratio, rand_flip=self.cfg.rand_flip, eval_tfm=False)
        elif self.split == "test" or self.split == "val":
            self.video_transform = VideoTransform(
                crop_size=self.cfg.crop_size, eval_tfm=True)
        else:
            raise ValueError(f"Unknown split: {self.split}")

    @property
    def data_size(self) -> int:
        return len(self.annotations)

    def _get_seeded_eval_start_idx(self, video_id: str, total_frames: int, frame_num: int) -> int:
        max_start = total_frames - frame_num
        if max_start <= 0:
            return 0

        digest = hashlib.sha1(
            f"{self.cfg.eval_seed}:{video_id}:{frame_num}".encode("utf-8")
        ).digest()
        return int.from_bytes(digest[:8], byteorder="big", signed=False) % (max_start + 1)

    def _get_eval_start_idx(self, video_id: str, total_frames: int, frame_num: int) -> int:
        if self.cfg.eval_clip_sampling == 'middle':
            return (total_frames - frame_num) // 2
        if self.cfg.eval_clip_sampling == 'seeded_random':
            return self._get_seeded_eval_start_idx(video_id, total_frames, frame_num)
        raise ValueError(
            f"Unknown eval_clip_sampling setting: {self.cfg.eval_clip_sampling}"
        )

    def _load_video_frames(self, video_path: str) -> Tensor:
        """
        Load video frames using decord.

        Returns:
            video: Tensor of shape (T, H, W, C) with values in [0, 255] uint8
        """

        if self.video_cache is not None and video_path in self.video_cache:
            return self.video_cache[video_path]

        # Load video
        vr = read_video_with_retry(video_path, retries=5)
        total_frames = len(vr)

        # Determine frame indices to sample
        frame_num = min(self.cfg.num_frames, total_frames)

        if self.cfg.frame_rate_type == 'uniform':
            # Uniform sampling: evenly spaced frames
            frame_idx = [int(x * total_frames / frame_num)
                         for x in range(frame_num)]
        elif self.cfg.frame_rate_type == 'native':
            # Native sampling: random consecutive segment
            if total_frames >= frame_num:
                start_idx = np.random.randint(0, total_frames - frame_num + 1)
                if self.split == "test" or self.split == "val":
                    start_idx = self._get_eval_start_idx(video_path, total_frames, frame_num)
            else:
                start_idx = 0
            frame_idx = list(range(start_idx, start_idx + frame_num))
        else:
            raise ValueError(
                f"Unknown frame_rate setting: {self.cfg.frame_rate_type}")

        # Load frames
        video = vr.get_batch(frame_idx)  # Shape: (T, H, W, C)

        # Cache if enabled
        if self.video_cache is not None:
            self.video_cache[video_path] = video

        return video

    def load(self, index: int) -> dict:
        item = self.annotations.iloc[index]

        # Load video
        video_path = os.path.join(self.cfg.root, item["path"])

        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        video = self._load_video_frames(video_path)  # (T, H, W, C), uint8

        # Apply RandAugment if enabled (needs TCHW format)
        if self.cfg.augment is not None:
            video = self.cfg.augment(video.permute(
                0, -1, 1, 2)).permute(0, 2, 3, 1)

        # Normalize and rearrange: (T, H, W, C) -> (C, T, H, W)
        video = video.permute(-1, 0, 1, 2).float() / 255.0

        # Apply spatial transforms
        video = self.video_transform(video)

        # Pad if video is shorter than expected
        if video.shape[1] < self.cfg.num_frames:
            padding = (0, 0, 0, 0, 0, self.cfg.num_frames - video.shape[1])
            video = F.pad(video, padding, mode='replicate')

        # Convert to TCHW if requested
        if self.cfg.output_format == 'TCHW':
            video = video.permute(1, 0, 2, 3)  # (C, T, H, W) -> (T, C, H, W)

        if "kinetics" in item["path"]:
            label = item["label"]  # Kinetics-600 has numeric labels
        else:
            if len(self.cfg.datasets) > 1:
                # Offset UCF-101 labels to avoid overlap with Kinetics-600
                label = item["label"] + 600
            else:
                label = item["label"]

        sample = {
            "scene_name": item['path'],
            "frame_rate": float(self.cfg.frame_rate),
            "path": str(video_path),
            "action": str(item['action']),
            "video": video,
            "label": label,
        }

        return sample

    def apply_batch_shim(self, batch: BatchedVideoExample) -> BatchedExample:
        """Apply any necessary modifications to the batched example."""

        result: BatchedExample = {
            "scene_name": batch["scene_name"],
            "index": batch["index"],
            "frame_rate": batch["frame_rate"],
            "video": batch["video"],  # Main video → image
            "action": batch["action"],
            "label": batch["label"],
        }

        if "text" in batch:
            result["text"] = batch["text"]
        return result
