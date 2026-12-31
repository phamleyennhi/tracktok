"""Read precomputed YTVIS-2021 webdataset shards and prepare full videos + GT.

The shards at ``data/YTVIS2021/ytvis2021/`` (override with ``--shard_dir`` or the
``YTVIS_SHARD_DIR`` env var) are written by SlotContrast's data pipeline
(``data/save_ytvis2021.py`` in https://github.com/martius-lab/slotcontrast) using the
exact 2775/210 train/val split this project matches. Each sample holds:
    <vid>.video.npy          (T, H, W, 3) uint8   -- full video, short side 320
    <vid>.segmentations.npy  (T, H, W, O) uint8   -- per-instance masks
                                                     (channel o = object track o,
                                                      value = category id where present)

We reproduce the model's eval spatial transform exactly (short-side Resize to
``crop`` + CenterCrop, matching ``VideoTransform(eval_tfm=True)``) so RGB fed to
the encoder and GT masks share the same field of view, then downsample GT to the
metric resolution. RGB is returned in [-1, 1] (what ``_encode_with_vjepa``
expects); GT is a per-frame integer instance map with 0 = background and an
``ignore`` mask marking pixels where GT instances overlap.
"""
from __future__ import annotations

import glob
import io
import os
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torchvision.transforms import CenterCrop, Resize
from torchvision.transforms import InterpolationMode

SHARD_DIR = os.environ.get("YTVIS_SHARD_DIR", "data/YTVIS2021/ytvis2021")
SPLIT_TO_GLOB = {
    "val": "ytvis-validation-*.tar",
    "train": "ytvis-train-*.tar",
}


@dataclass
class EvalVideo:
    key: str
    rgb: Tensor          # (3, T, crop, crop) float in [-1, 1]  -- model input
    gt_id: Tensor        # (T, es, es) long, 0=bg, 1..O object ids  -- metric resolution
    ignore: Tensor       # (T, es, es) bool, True where GT instances overlap (excluded)
    n_frames: int
    n_objects: int


def iter_raw_samples(
    split: str,
    shard_dir: str = SHARD_DIR,
    shard_id: int = 0,
    num_shards: int = 1,
    gt_dir: str | None = None,
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield (key, video (T,H,W,3) uint8, seg (T,H,W,O) uint8) from a split's shards.

    For distributed sweeps, ``num_shards``>1 partitions the tar files across tasks
    (tar ``i`` handled by task ``i % num_shards``), so each task only reads its own
    tars -- avoids every task decompressing the whole split.

    The train shards carry no `segmentations.npy`; pass ``gt_dir`` to load per-video GT
    masks from ``<gt_dir>/<key>.npz``. Videos with no mask in either place are skipped.
    """
    pattern = f"{shard_dir}/{SPLIT_TO_GLOB[split]}"
    tars = sorted(glob.glob(pattern))
    for ti, shard in enumerate(tars):
        if num_shards > 1 and ti % num_shards != shard_id:
            continue
        tf = tarfile.open(shard)
        members: dict[str, dict[str, str]] = defaultdict(dict)
        for n in tf.getnames():
            if "." in n:
                k, ext = n.split(".", 1)
                members[k][ext] = n
        for k in sorted(members, key=lambda x: int(x)):
            d = members[k]
            if "video.npy" not in d:
                continue
            if "segmentations.npy" in d:
                seg = np.load(io.BytesIO(tf.extractfile(d["segmentations.npy"]).read()))
            elif gt_dir is not None and os.path.exists(os.path.join(gt_dir, f"{k}.npz")):
                seg = np.load(os.path.join(gt_dir, f"{k}.npz"))["segmentations"]
            else:
                continue
            vid = np.load(io.BytesIO(tf.extractfile(d["video.npy"]).read()))
            yield k, vid, seg


def prepare_video(
    vid: np.ndarray,
    seg: np.ndarray,
    key: str,
    crop: int = 518,
    eval_size: int = 518,
) -> EvalVideo:
    """Transform one raw sample into model input RGB + metric-resolution GT."""
    T = vid.shape[0]
    resize_rgb = Resize(size=crop, antialias=True)
    resize_m = Resize(size=crop, interpolation=InterpolationMode.NEAREST, antialias=False)
    ccrop = CenterCrop(crop)

    # RGB: (T,H,W,3) uint8 -> (3,T,H,W) [0,1] -> resize+crop -> [-1,1]
    rgb = torch.from_numpy(vid).permute(3, 0, 1, 2).float() / 255.0
    rgb = ccrop(resize_rgb(rgb))                 # (3, T, crop, crop)
    rgb = 2.0 * rgb - 1.0

    # Per-instance binary masks: (T,H,W,O) -> (O,T,H,W) -> resize(nearest)+crop
    n_obj = seg.shape[-1]
    inst = torch.from_numpy((seg > 0).astype(np.uint8)).permute(3, 0, 1, 2).float()
    inst = ccrop(resize_m(inst)) > 0.5           # (O, T, crop, crop) bool

    present = inst
    count = present.sum(0)                        # (T, crop, crop)
    # instance id = first present channel + 1; bg where none present.
    ids = present.float().argmax(0).long() + 1
    gt_id = torch.where(count >= 1, ids, torch.zeros_like(ids))
    ignore = count > 1                            # overlap pixels excluded from metrics

    # Downsample GT to metric resolution (nearest keeps labels).
    gt_es = F.interpolate(gt_id[:, None].float(), size=(eval_size, eval_size), mode="nearest")[:, 0].long()
    ig_es = F.interpolate(ignore[:, None].float(), size=(eval_size, eval_size), mode="nearest")[:, 0] > 0.5

    return EvalVideo(
        key=key,
        rgb=rgb,
        gt_id=gt_es,
        ignore=ig_es,
        n_frames=T,
        n_objects=int(n_obj),
    )


def iter_eval_videos(
    split: str,
    crop: int = 518,
    eval_size: int = 518,
    limit: int | None = None,
    shard_dir: str = SHARD_DIR,
    shard_id: int = 0,
    num_shards: int = 1,
    gt_dir: str | None = None,
) -> Iterator[EvalVideo]:
    """Yield prepared EvalVideo objects for a split (optionally sharded / capped)."""
    for i, (key, vid, seg) in enumerate(
        iter_raw_samples(split, shard_dir, shard_id=shard_id, num_shards=num_shards, gt_dir=gt_dir)
    ):
        if limit is not None and i >= limit:
            break
        yield prepare_video(vid, seg, key, crop=crop, eval_size=eval_size)
