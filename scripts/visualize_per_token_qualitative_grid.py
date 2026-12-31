"""Generate 3-row qualitative figures for per-token visualization videos.

For each video directory under each input root, produce a single PNG with:
- Row 1: original_frames
- Row 2: reconstruction_frames
- Row 3: latent_pca_frames
each sampled every 2 frames (8 columns from 16-frame clips).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_ROOTS = [
    "outputs/token_vis/per_token_visualization/"
    "vae_16x128x128/ae_vjepa2_1_pe_shared_identity_32_dim128_multi_query_K32/"
    "val/video_dataset/per_token_visualization/per_token_vis",
    "outputs/token_vis/per_token_visualization/"
    "vae_16x128x128/ae_vjepa2_1_pe_shared_identity_128_dim128_multi_query_K32/"
    "val/video_dataset/per_token_visualization/per_token_vis",
    "outputs/token_vis/per_token_visualization/"
    "vae_16x128x128/ae_vjepa2_1_pe_shared_identity_256_dim64_multi_query_K16/"
    "val/video_dataset/per_token_visualization/per_token_vis",
]

ROW_DIRS = ("original_frames", "reconstruction_frames", "latent_pca_frames")
NUM_FRAMES = 16
STRIDE = 2  # -> 8 columns


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--roots",
        nargs="+",
        default=DEFAULT_ROOTS,
        help="One or more per_token_vis directories to process.",
    )
    p.add_argument(
        "--out-dirname",
        default="qualitative_grids",
        help="Subfolder name under each root where output PNGs are written.",
    )
    p.add_argument("--pad", type=int, default=2)
    p.add_argument("--pad-value", type=int, default=255)
    return p.parse_args()


def load_row(video_dir: Path, sub: str) -> np.ndarray:
    d = video_dir / sub
    frames = sorted(d.glob("frame_*.png"))
    if len(frames) < NUM_FRAMES:
        raise FileNotFoundError(f"{d}: {len(frames)} frames, expected >= {NUM_FRAMES}")
    selected = [frames[i] for i in range(0, NUM_FRAMES, STRIDE)]
    arrs = [np.asarray(Image.open(f).convert("RGB")) for f in selected]
    return np.stack(arrs, axis=0)  # (8, H, W, 3)


def make_grid(rows: list[np.ndarray], pad: int, pad_value: int) -> np.ndarray:
    n_rows = len(rows)
    n_cols, h, w, c = rows[0].shape
    out_h = n_rows * h + (n_rows - 1) * pad
    out_w = n_cols * w + (n_cols - 1) * pad
    canvas = np.full((out_h, out_w, c), pad_value, dtype=np.uint8)
    for i, row in enumerate(rows):
        for j in range(n_cols):
            y = i * (h + pad)
            x = j * (w + pad)
            canvas[y : y + h, x : x + w] = row[j]
    return canvas


def process_video(video_dir: Path, out_path: Path, pad: int, pad_value: int) -> None:
    rows = [load_row(video_dir, sub) for sub in ROW_DIRS]
    # Verify equal frame size across rows.
    shapes = {r.shape for r in rows}
    if len(shapes) != 1:
        raise ValueError(f"Inconsistent frame shapes in {video_dir}: {shapes}")
    grid = make_grid(rows, pad, pad_value)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_path)


def main() -> None:
    args = parse_args()
    for root in args.roots:
        root_path = Path(root)
        out_dir = root_path.parent / args.out_dirname
        videos = sorted(p for p in root_path.iterdir() if p.is_dir())
        for v in videos:
            try:
                process_video(v, out_dir / f"{v.name}.png", args.pad, args.pad_value)
                print(f"wrote {out_dir / (v.name + '.png')}")
            except FileNotFoundError as exc:
                print(f"SKIP {v}: {exc}")


if __name__ == "__main__":
    main()
