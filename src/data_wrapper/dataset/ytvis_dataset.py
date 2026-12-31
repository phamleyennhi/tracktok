"""
YouTube-VIS 2021 dataset reading original JPEG frames.

Reproduces the exact train/validation split used by the slotcontrast baseline
(`data/save_ytvis2021.py` in https://github.com/martius-lab/slotcontrast): videos are taken in the order they
appear in the official `train/instances.json` (== `YTVOS.getVidIds()` insertion order), and the
last `num_val_videos` (210) are the validation set, the rest are training. Frames for each video
come from `vid["file_names"]` under `train/JPEGImages/`, the same field slotcontrast uses, so the
frame set/order is identical.

Unlike the Kinetics/UCF `VideoDataset`, the media is frame folders rather than encoded video
files, so we override frame loading and the split logic while inheriting all spatial transforms,
clip sampling, normalization and batching from `VideoDataset`.
"""
import json
import os
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from torch import Tensor

from . import register_dataset
from .video_dataset import VideoDataset, VideoDatasetCfg

# Some YTVIS JPEGs are not perfectly terminated; tolerate that rather than crashing a worker.
ImageFile.LOAD_TRUNCATED_IMAGES = True


@dataclass(kw_only=True)
class YTVISDatasetCfg(VideoDatasetCfg):
    """Configuration for the YouTube-VIS 2021 frame-folder dataset."""

    root: os.PathLike | str = "data/YTVIS2021"
    instances_subpath: str = "train/instances.json"
    frames_subdir: str = "train/JPEGImages"
    # slotcontrast split constant: last `num_val_videos` videos (in instances.json order)
    # form the validation set, the rest are training.
    num_val_videos: int = 210
    # Which split's videos to read. `split` otherwise decides both the video list
    # and the transforms/clip sampling; this decouples them, so the 2775 training
    # videos can be scored with deterministic eval transforms (FVD needs far more
    # than 210 samples to condition its 400x400 covariance). None follows `split`.
    videos_split: Literal["train", "val"] | None = None


@register_dataset("ytvis2021", YTVISDatasetCfg)
class YTVISDataset(VideoDataset):
    """YouTube-VIS 2021 dataset (original JPEG frames, slotcontrast 2775/210 split)."""

    def _load_annotations(self) -> pd.DataFrame:
        """Return one row per video of the current split, with columns video_id, file_names, action.

        YTVIS has no action labels; `action` is set to the video id so evaluations that group
        by action class (e.g. recon_feature_visualization) treat each video as its own class.
        """
        manifest = self._load_split_manifest(self.cfg.videos_split or self.split)
        df = pd.DataFrame(manifest, columns=["video_id", "file_names"])
        df["action"] = df["video_id"].astype(str)
        return df

    # ------------------------------------------------------------------ split manifest
    def _split_manifest_path(self, split: str) -> str:
        # "test" reuses the validation videos (we only carve train/val out of the official train set)
        tag = "train" if split == "train" else "val"
        instances_dir = os.path.dirname(os.path.join(self.cfg.root, self.cfg.instances_subpath))
        return os.path.join(instances_dir, f"ytvis2021_split_{tag}.json")

    def _load_split_manifest(self, split: str) -> list[dict]:
        path = self._split_manifest_path(split)
        if not os.path.isfile(path):
            self._build_split_manifests()
        with open(path, "r") as f:
            return json.load(f)

    def _build_split_manifests(self) -> None:
        """One-time: read the 619 MB instances.json and cache small per-split manifests.

        Avoids loading the full annotation file in every dataloader worker.
        """
        instances_path = os.path.join(self.cfg.root, self.cfg.instances_subpath)
        with open(instances_path, "r") as f:
            instances = json.load(f)

        # File order of the `videos` array == YTVOS.getVidIds() insertion order in slotcontrast.
        videos = [
            {"video_id": int(v["id"]), "file_names": list(v["file_names"])}
            for v in instances["videos"]
        ]
        n_val = self.cfg.num_val_videos
        splits = {"train": videos[:-n_val], "val": videos[-n_val:]}

        for tag, entries in splits.items():
            out_path = self._split_manifest_path(tag)
            tmp_path = out_path + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(entries, f)
            os.replace(tmp_path, out_path)  # atomic, avoids partial files under concurrent workers

    # ------------------------------------------------------------------ frame loading
    def _read_clip(self, video_id: str, file_names: list[str]) -> Tensor:
        """Read `num_frames` consecutive JPEGs as a (T, H, W, C) uint8 tensor."""
        total = len(file_names)
        frame_num = min(self.cfg.num_frames, total)

        if self.split == "train":
            start_idx = np.random.randint(0, total - frame_num + 1) if total > frame_num else 0
        else:
            start_idx = self._get_eval_start_idx(video_id, total, frame_num)

        frames = []
        for fn in file_names[start_idx:start_idx + frame_num]:
            frame_path = os.path.join(self.cfg.root, self.cfg.frames_subdir, fn)
            with Image.open(frame_path) as img:
                frames.append(torch.from_numpy(np.array(img.convert("RGB"), dtype=np.uint8)))
        return torch.stack(frames, dim=0)  # (T, H, W, C)

    def load(self, index: int) -> dict:
        item = self.annotations.iloc[index]
        video_id = str(item["video_id"])
        file_names = item["file_names"]

        video = self._read_clip(video_id, file_names)  # (T, H, W, C), uint8

        # RandAugment (if enabled) expects TCHW
        if self.cfg.augment is not None:
            video = self.cfg.augment(video.permute(0, -1, 1, 2)).permute(0, 2, 3, 1)

        # Normalize and rearrange: (T, H, W, C) -> (C, T, H, W), values in [0, 1]
        video = video.permute(-1, 0, 1, 2).float() / 255.0

        # Spatial transforms (short-side resize + crop), identical to VideoDataset
        video = self.video_transform(video)

        # Pad temporally if the video was shorter than num_frames (repeat last frame).
        if video.shape[1] < self.cfg.num_frames:
            n_pad = self.cfg.num_frames - video.shape[1]
            video = torch.cat([video, video[:, -1:].repeat(1, n_pad, 1, 1)], dim=1)

        if self.cfg.output_format == "TCHW":
            video = video.permute(1, 0, 2, 3)  # (C, T, H, W) -> (T, C, H, W)

        return {
            "scene_name": video_id,
            "frame_rate": float(self.cfg.frame_rate),
            "path": os.path.join(self.cfg.root, self.cfg.frames_subdir, file_names[0]),
            "action": "",
            "video": video,
            "label": 0,
        }
