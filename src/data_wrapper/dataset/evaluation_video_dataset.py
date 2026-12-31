"""
Video dataset for evaluation-time clip selection.

By default it splits each video into non-overlapping chunks of ``num_frames``
consecutive frames (matching the EVATok protocol), but it can also select a
single deterministic clip per video using a fixed seed.
"""

from . import register_dataset
from .video_utils import VideoTransform, read_video_with_retry
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NotRequired

import os
import pickle
import hashlib
import decord
import pandas as pd
import torch.nn.functional as F

from torch import Tensor
from jaxtyping import Float, Int64
from tqdm import tqdm

from src.type_extensions import (
    ConditioningCfg,
    Split,
    Modality,
    VideoPreprocessingFPS,
    BatchedExample,
)
from .uncompressed_dataset import UncompressedDataset, UncompressedDatasetCfg
from .dataset import UnbatchedDataExample, BatchedDataExample

decord.bridge.set_bridge("torch")


class UnbatchedVideoExample(UnbatchedDataExample):
    scene_name: str
    index: int
    frame_rate: float
    path: str
    action: str
    label: int
    video: Float[Tensor, "frame channel height width"]
    text: NotRequired[str]


class BatchedVideoExample(BatchedDataExample):
    scene_name: list[str]
    index: Int64[Tensor, "batch"]
    frame_rate: Float[Tensor, "batch"]
    path: list[str]
    action: list[str]
    label: list[int]
    video: Float[Tensor, "batch frame channel height width"]
    text: NotRequired[list[str]]


@dataclass(kw_only=True)
class EvaluationVideoDatasetCfg(UncompressedDatasetCfg):
    """Configuration for deterministic evaluation-time video clip selection."""

    root: Path = Path("data/")
    frame_step_size: int = 1
    frame_rate: float = VideoPreprocessingFPS
    modalities: list[Modality] | None = field(
        default_factory=lambda: ["video"]
    )

    num_frames: int = 16
    crop_size: int = 128
    output_format: str = "TCHW"
    eval_clip_sampling: Literal["all_chunks", "middle", "seeded_random"] = (
        "all_chunks"
    )
    eval_seed: int = 1234

    datasets: list[str] = field(
        default_factory=lambda: ["kinetics-dataset/k600", "ucf101-dataset"]
    )

    # Cache directory for the index map (set to None to use root/.cache)
    index_cache_dir: str | None = None


@register_dataset("evaluation_video_dataset", EvaluationVideoDatasetCfg)
class EvaluationVideoDataset(
    UncompressedDataset[
        EvaluationVideoDatasetCfg,
        UnbatchedVideoExample,
        BatchedVideoExample,
    ]
):
    """
     Evaluation video dataset that can either:
     1. split every video into non-overlapping chunks of ``num_frames``
         consecutive frames, or
     2. select a single deterministic clip per video.

     With ``eval_clip_sampling='all_chunks'``, a 100-frame video with
     ``num_frames=16`` produces 6 clips:
     [0-15], [16-31], [32-47], [48-63], [64-79], [80-95].
     Leftover frames are discarded.
    """

    def __init__(
        self,
        cfg: EvaluationVideoDatasetCfg,
        conditioning_cfg: ConditioningCfg,
        modalities: list[Modality],
        split: Split,
        deterministic: bool = False,
    ) -> None:
        self.cfg = cfg
        self.split = split

        # Load annotations
        self.annotations = self._load_annotations()

        # Build (or load from cache) the index map that maps each dataset
        # index to (annotation_row_idx, start_frame, end_frame).
        self._index_map: list[tuple[int, int, int]] = self._build_index_map()

        # Set up eval transforms
        self.video_transform = VideoTransform(
            crop_size=cfg.crop_size, eval_tfm=True
        )

        super().__init__(cfg, conditioning_cfg, modalities, split, deterministic)

        self.video_cache = None

    # ------------------------------------------------------------------
    # Annotations
    # ------------------------------------------------------------------

    def _load_annotations(self) -> pd.DataFrame:
        annotations = pd.DataFrame()
        for dataset_name in self.cfg.datasets:
            path = Path(
                self.cfg.root / dataset_name / "annotations" / f"{self.split}.csv"
            )
            single = pd.read_csv(path)
            annotations = pd.concat([annotations, single], ignore_index=True)
        return annotations

    # ------------------------------------------------------------------
    # Clip-selection index map
    # ------------------------------------------------------------------

    def _get_seeded_eval_start_idx(
        self, video_id: str, total_frames: int, frame_num: int
    ) -> int:
        max_start = total_frames - frame_num
        if max_start <= 0:
            return 0

        digest = hashlib.sha1(
            f"{self.cfg.eval_seed}:{video_id}:{frame_num}".encode("utf-8")
        ).digest()
        return (
            int.from_bytes(digest[:8], byteorder="big", signed=False)
            % (max_start + 1)
        )

    def _get_eval_start_idx(
        self, video_id: str, total_frames: int, frame_num: int
    ) -> int:
        if self.cfg.eval_clip_sampling == "middle":
            return (total_frames - frame_num) // 2
        if self.cfg.eval_clip_sampling == "seeded_random":
            return self._get_seeded_eval_start_idx(
                video_id, total_frames, frame_num
            )
        raise ValueError(
            f"Unknown eval_clip_sampling setting: {self.cfg.eval_clip_sampling}"
        )

    def _cache_path(self) -> Path:
        if self.cfg.index_cache_dir is not None:
            cache_dir = Path(self.cfg.index_cache_dir)
        else:
            cache_dir = Path(self.cfg.root) / ".cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Indices refer to rows in the ordered annotation files. A different
        # root, replacement CSV or changed dataset order needs a new map.
        digest = hashlib.sha256()
        for dataset in self.cfg.datasets:
            path = self.cfg.root / dataset / "annotations" / f"{self.split}.csv"
            digest.update(str(path.absolute()).encode())
            digest.update(str(path.resolve()).encode())
            digest.update(path.read_bytes())
        h = digest.hexdigest()[:16]
        name = (
            f"eval_video_index_{self.split}_{self.cfg.eval_clip_sampling}"
            f"_seed{self.cfg.eval_seed}_f{self.cfg.num_frames}_{h}.pkl"
        )
        return cache_dir / name

    def _build_index_map(self) -> list[tuple[int, int, int]]:
        cache = self._cache_path()
        if cache.exists():
            with open(cache, "rb") as f:
                index_map = pickle.load(f)
            print(
                f"[EvaluationVideoDataset] Loaded index map from cache "
                f"({len(index_map)} clips): {cache}"
            )
            return index_map

        if self.cfg.eval_clip_sampling == "all_chunks":
            print(
                f"[EvaluationVideoDataset] Building all-chunks index map for "
                f"{len(self.annotations)} videos …"
            )
        else:
            print(
                f"[EvaluationVideoDataset] Building {self.cfg.eval_clip_sampling} "
                f"index map for {len(self.annotations)} videos …"
            )

        index_map: list[tuple[int, int, int]] = []
        for ann_idx in tqdm(
            range(len(self.annotations)), desc="Indexing videos"
        ):
            item = self.annotations.iloc[ann_idx]
            video_path = os.path.join(self.cfg.root, item["path"])
            if not os.path.exists(video_path):
                continue
            try:
                vr = decord.VideoReader(video_path)
            except Exception as e:
                print(f"[EvaluationVideoDataset] Skipping {video_path}: {e}")
                continue
            total_frames = len(vr)

            frame_num = min(self.cfg.num_frames, total_frames)
            if frame_num <= 0:
                continue

            if self.cfg.eval_clip_sampling == "all_chunks":
                n_groups = total_frames // self.cfg.num_frames
                for i in range(n_groups):
                    start = i * self.cfg.num_frames
                    end = (i + 1) * self.cfg.num_frames
                    index_map.append((ann_idx, start, end))
            else:
                start = self._get_eval_start_idx(
                    str(item["path"]), total_frames, frame_num
                )
                end = start + frame_num
                index_map.append((ann_idx, start, end))

        if not index_map:
            raise ValueError(
                f"No usable clips for {self.cfg.datasets} ({self.split}) under "
                f"{self.cfg.root}. Check the annotation paths and video files."
            )

        # Atomic write: concurrent builders (DDP ranks, parallel jobs) never see a partial file.
        tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(index_map, f)
        os.replace(tmp, cache)
        print(
            f"[EvaluationVideoDataset] Built index map with {len(index_map)} "
            f"clips, cached to {cache}"
        )
        return index_map

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    @property
    def loaded_resolution(self) -> tuple[int, int]:
        return (self.cfg.crop_size, self.cfg.crop_size)

    @property
    def data_size(self) -> int:
        return len(self._index_map)

    def load(self, index: int) -> dict:
        ann_idx, start, end = self._index_map[index]
        item = self.annotations.iloc[ann_idx]
        video_path = os.path.join(self.cfg.root, item["path"])

        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        # Load the specific chunk of frames
        vr = read_video_with_retry(video_path, retries=5)
        frame_idx = list(range(start, end))
        video = vr.get_batch(frame_idx)  # (T, H, W, C) uint8

        # (T, H, W, C) -> (C, T, H, W) float [0, 1]
        video = video.permute(-1, 0, 1, 2).float() / 255.0

        # Spatial transform (resize + center crop)
        video = self.video_transform(video)

        # Pad if needed (shouldn't happen with exact chunks, but be safe)
        if video.shape[1] < self.cfg.num_frames:
            padding = (0, 0, 0, 0, 0, self.cfg.num_frames - video.shape[1])
            video = F.pad(video, padding, mode="replicate")

        # Convert to TCHW if requested
        if self.cfg.output_format == "TCHW":
            video = video.permute(1, 0, 2, 3)  # (C, T, H, W) -> (T, C, H, W)

        if "kinetics" in item["path"]:
            label = item["label"]
        else:
            if len(self.cfg.datasets) > 1:
                label = item["label"] + 600
            else:
                label = item["label"]

        return {
            "scene_name": item["path"],
            "frame_rate": float(self.cfg.frame_rate),
            "path": str(video_path),
            "action": str(item["action"]),
            "video": video,
            "label": label,
        }

    def apply_batch_shim(self, batch: BatchedVideoExample) -> BatchedExample:
        result: BatchedExample = {
            "scene_name": batch["scene_name"],
            "index": batch["index"],
            "frame_rate": batch["frame_rate"],
            "video": batch["video"],
            "action": batch["action"],
            "label": batch["label"],
        }
        if "text" in batch:
            result["text"] = batch["text"]
        return result
