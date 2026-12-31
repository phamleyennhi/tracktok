"""
Per-token ownership visualization evaluation.

For each selected video:
1. Token masking: zero each token one-at-a-time, decode the rest.
2. Ownership: assign each pixel to the token whose ablation caused the
   largest reconstruction error (argmax of per-token L2 error).
3. Color coding: each token gets a unique color; pixels are painted
   with the owning token's color.

Outputs:
- Grid video of per-token ownership masks (colored, white background).
- Combined token color map video (all tokens).
- Comparison panels (configurable):
    For V-JEPA-based models with K-means query init:
    - original | recon | random overlay | latent_pca overlay | vjepa_kmeans_pca overlay
    - original | recon | vjepa pca feature map | kmeans cluster map (pca-colored) | latent_pca overlay
    For models without K-means query init (e.g. LARP, random-init V-JEPA2):
    - original | recon | random overlay | latent_pca overlay
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float, Integer
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

from src.misc.image_io import prep_images, prep_videos, save_image, save_video
from src.model_wrapper import AutoencoderModelWrapper
from src.model_wrapper.autoencoder.autoencoder import EncoderOutput
from src.type_extensions import Modality
from src.visualization.layout import hcat, vcat

import json
import logging

logger = logging.getLogger(__name__)

from ...dataset import Dataset
from . import register_autoencoding_evaluation
from .autoencoding_evaluation import (
    AutoencodingEvaluation,
    AutoencodingEvaluationCfg,
    BatchedEvaluationExample,
    EvaluationOutput,
)


# ---------------------------------------------------------------------------
#  Object-centricity metrics
# ---------------------------------------------------------------------------


def _compute_object_centricity_metrics(
    ownership: Integer[Tensor, "batch frame height width"],
    K_vis: int,
) -> dict[str, Tensor]:
    """Compute metrics quantifying how object-centric vs spatially-patchy tokens are.

    Returns a dict of scalar tensors (averaged over batch):
      - bbox_compactness:  mean(pixel_count / bbox_area). Rectangular tiles → ~1.0,
                           irregular object masks → lower.
      - boundary_complexity: mean(perimeter / sqrt(area)). Rectangles → ~4,
                             irregular shapes → higher.
      - temporal_iou: mean IoU of each token's mask between consecutive frames.
                      Static grid tiles → ~1.0; object-tracking tokens → moderate.
      - object_centricity_score: composite = boundary_complexity * (1 - bbox_compactness).
                                 Higher means more object-centric.
    """
    B, T, H, W = ownership.shape
    device = ownership.device

    compactness_vals = []
    complexity_vals = []
    temporal_iou_vals = []

    for b in range(B):
        for k in range(K_vis):
            mask = (ownership[b] == k)  # (T, H, W) bool

            # Skip tokens that own no pixels.
            pixel_count_per_frame = mask.sum(dim=(1, 2)).float()  # (T,)
            active_frames = pixel_count_per_frame > 0
            if active_frames.sum() == 0:
                continue

            # --- Bbox compactness (per frame, averaged) ---
            for f_idx in range(T):
                if not active_frames[f_idx]:
                    continue
                frame_mask = mask[f_idx]  # (H, W)
                ys, xs = torch.where(frame_mask)
                if ys.numel() == 0:
                    continue
                bbox_h = (ys.max() - ys.min() + 1).float()
                bbox_w = (xs.max() - xs.min() + 1).float()
                bbox_area = bbox_h * bbox_w
                compactness_vals.append(
                    pixel_count_per_frame[f_idx] / bbox_area.clamp(min=1)
                )

            # --- Boundary complexity (per frame, averaged) ---
            for f_idx in range(T):
                if not active_frames[f_idx]:
                    continue
                frame_mask = mask[f_idx].float()  # (H, W)
                area = frame_mask.sum()
                if area < 1:
                    continue
                # Perimeter: count pixels where at least one neighbor differs.
                padded = F.pad(frame_mask.unsqueeze(0).unsqueeze(0),
                                     (1, 1, 1, 1), mode='constant', value=0)
                padded = padded.squeeze(0).squeeze(0)
                # 4-connected boundary
                boundary = (
                    (padded[1:-1, 1:-1] != padded[:-2, 1:-1]) |
                    (padded[1:-1, 1:-1] != padded[2:, 1:-1]) |
                    (padded[1:-1, 1:-1] != padded[1:-1, :-2]) |
                    (padded[1:-1, 1:-1] != padded[1:-1, 2:])
                )
                perimeter = (boundary & frame_mask.bool()).float().sum()
                complexity_vals.append(perimeter / area.sqrt())

            # --- Temporal IoU between consecutive frames ---
            for f_idx in range(T - 1):
                if not (active_frames[f_idx] and active_frames[f_idx + 1]):
                    continue
                m0 = mask[f_idx]
                m1 = mask[f_idx + 1]
                intersection = (m0 & m1).float().sum()
                union = (m0 | m1).float().sum()
                if union > 0:
                    temporal_iou_vals.append(intersection / union)

    metrics = {}

    if compactness_vals:
        c = torch.stack(compactness_vals).mean()
        metrics["bbox_compactness"] = c
    else:
        metrics["bbox_compactness"] = torch.tensor(0.0, device=device)

    if complexity_vals:
        cx = torch.stack(complexity_vals).mean()
        metrics["boundary_complexity"] = cx
    else:
        metrics["boundary_complexity"] = torch.tensor(0.0, device=device)

    if temporal_iou_vals:
        t = torch.stack(temporal_iou_vals).mean()
        metrics["temporal_iou"] = t
    else:
        metrics["temporal_iou"] = torch.tensor(0.0, device=device)

    # Composite score: high boundary complexity + low bbox compactness → object-centric.
    comp = metrics["bbox_compactness"]
    cplx = metrics["boundary_complexity"]
    metrics["object_centricity_score"] = cplx * (1.0 - comp)

    return metrics


def _compute_semantic_coherence(
    ownership: Integer[Tensor, "batch frame height width"],
    patch_tokens: Float[Tensor, "batch n_patches d"],
    K_vis: int,
    vjepa_token_t: int,
    vjepa_token_h: int,
    vjepa_token_w: int,
    frame_num: int,
    height: int,
    width: int,
) -> dict[str, Tensor]:
    """Compute within-token V-JEPA feature variance (lower = more semantically coherent).

    For each token, find the V-JEPA patches it owns (via upscaled ownership map),
    and compute the mean cosine distance of those patches to their centroid.
    """
    B = ownership.shape[0]
    device = ownership.device

    coherence_vals = []

    for b in range(B):
        # Downsample ownership to patch grid: (vjepa_token_t, vjepa_token_h, vjepa_token_w)
        own_b = ownership[b].float().unsqueeze(0).unsqueeze(0)  # (1, 1, F, H, W)
        own_down = F.interpolate(
            own_b,
            size=(vjepa_token_t, vjepa_token_h, vjepa_token_w),
            mode="nearest",
        ).long().squeeze(0).squeeze(0)  # (Tp, Hp, Wp)
        own_flat = own_down.reshape(-1)  # (N_patches,)

        tokens_b = patch_tokens[b]  # (N_patches, D)
        tokens_b = F.normalize(tokens_b.float(), dim=-1)

        for k in range(K_vis):
            patch_mask = (own_flat == k)
            if patch_mask.sum() < 2:
                continue
            feats = tokens_b[patch_mask]  # (n, D)
            centroid = feats.mean(dim=0, keepdim=True)
            centroid = F.normalize(centroid, dim=-1)
            cos_sim = (feats * centroid).sum(dim=-1)  # (n,)
            coherence_vals.append(cos_sim.mean())

    if coherence_vals:
        return {"semantic_coherence": torch.stack(coherence_vals).mean()}
    return {"semantic_coherence": torch.tensor(0.0, device=device)}


def _pca_token_colors(
    latent: Float[Tensor, "num_tokens d_latent"],
) -> Float[Tensor, "num_tokens 3"]:
    """Derive RGB colors from PCA on token features.

    Projects tokens onto the top-3 principal components and normalizes
    each component to [0, 1], so tokens with similar features get similar colors.
    """
    # Center the tokens (cast to float32 – SVD is not implemented for bfloat16).
    centered = (latent - latent.mean(dim=0, keepdim=True)).float()
    # SVD to get principal components.
    _, _, Vh = torch.linalg.svd(centered, full_matrices=False)
    # Project onto top-3 components: (K, 3).
    n_components = min(3, Vh.shape[0])
    proj = centered @ Vh[:n_components].T  # (K, n_components)
    # Pad to 3 channels if fewer than 3 components.
    if n_components < 3:
        proj = torch.nn.functional.pad(proj, (0, 3 - n_components))
    # Normalize each component independently to [0, 1].
    mins = proj.min(dim=0).values
    maxs = proj.max(dim=0).values
    span = (maxs - mins).clamp(min=1e-8)
    colors = (proj - mins) / span
    return colors.float()


def _vjepa_kmeans_pca_colors(
    patch_tokens: Float[Tensor, "n_patches d"],
    centroids: Float[Tensor, "num_tokens d"],
) -> Float[Tensor, "num_tokens 3"]:
    """Derive token colors by projecting k-means centroids into V-JEPA2 PCA space.

    Fits PCA on V-JEPA2 patch features, then projects the k-means centroids
    (used to initialize bottleneck queries) into the same space for coloring.
    """
    # Fit PCA on patch tokens (float32 – SVD not implemented for bfloat16).
    patch_tokens = patch_tokens.float()
    centroids = centroids.float()
    mean = patch_tokens.mean(dim=0, keepdim=True)
    centered_patches = patch_tokens - mean
    _, _, Vh = torch.linalg.svd(centered_patches, full_matrices=False)
    n_components = min(3, Vh.shape[0])

    # Project centroids into the patch PCA space.
    centered_centroids = centroids - mean
    proj = centered_centroids @ Vh[:n_components].T  # (K, n_components)
    if n_components < 3:
        proj = torch.nn.functional.pad(proj, (0, 3 - n_components))

    # Normalize using the patch token projection range for consistent scaling.
    patch_proj = centered_patches @ Vh[:n_components].T
    if n_components < 3:
        patch_proj = torch.nn.functional.pad(patch_proj, (0, 3 - n_components))
    mins = patch_proj.min(dim=0).values
    maxs = patch_proj.max(dim=0).values
    span = (maxs - mins).clamp(min=1e-8)
    colors = ((proj - mins) / span).clamp(0.0, 1.0)
    return colors.float()


def _pca_patch_colors(
    patch_tokens: Float[Tensor, "n_patches d"],
) -> tuple[
    Float[Tensor, "n_patches 3"],
    Float[Tensor, "1 d"],
    Float[Tensor, "n_components d"],
    Float[Tensor, "3"],
    Float[Tensor, "3"],
]:
    """PCA-project patch tokens to 3 components, normalize to [0, 1] RGB."""
    # Cast to float32 – SVD is not implemented for bfloat16.
    patch_tokens = patch_tokens.float()
    mean = patch_tokens.mean(dim=0, keepdim=True)
    centered = patch_tokens - mean
    _, _, Vh = torch.linalg.svd(centered, full_matrices=False)
    n_components = min(3, Vh.shape[0])
    proj = centered @ Vh[:n_components].T
    if n_components < 3:
        proj = torch.nn.functional.pad(proj, (0, 3 - n_components))
    mins = proj.min(dim=0).values
    maxs = proj.max(dim=0).values
    span = (maxs - mins).clamp(min=1e-8)
    colors = ((proj - mins) / span).clamp(0.0, 1.0)
    return colors.float(), mean, Vh[:n_components], mins, span


def _project_centroids_pca(
    centroids: Float[Tensor, "k d"],
    mean: Float[Tensor, "1 d"],
    Vh: Float[Tensor, "n_components d"],
    mins: Float[Tensor, "3"],
    span: Float[Tensor, "3"],
) -> Float[Tensor, "k 3"]:
    """Project cluster centroids to the patch-token PCA space for coloring."""
    centered = centroids - mean
    n_components = Vh.shape[0]
    proj = centered @ Vh.T
    if n_components < 3:
        proj = torch.nn.functional.pad(proj, (0, 3 - n_components))
    return ((proj - mins) / span).clamp(0.0, 1.0).float()


def _cluster_patch_tokens_with_model(
    autoencoder,
    patch_tokens: Float[Tensor, "batch n_patches d"],
) -> tuple[
    Integer[Tensor, "batch n_patches"],
    Float[Tensor, "batch n_clusters d"],
]:
    """Run the autoencoder's own patch clustering deterministically when available."""
    if hasattr(autoencoder, "_kmeans_with_assignments"):
        try:
            centroids, one_hot, _ = autoencoder._kmeans_with_assignments(
                patch_tokens,
                kmeans_deterministic=True,
            )
        except TypeError:
            centroids, one_hot, _ = autoencoder._kmeans_with_assignments(
                patch_tokens,
            )
        return one_hot.argmax(dim=2).long(), centroids

    if hasattr(autoencoder, "_kmeans_init_queries"):
        try:
            centroids = autoencoder._kmeans_init_queries(
                patch_tokens,
                kmeans_deterministic=True,
            )
        except TypeError:
            centroids = autoencoder._kmeans_init_queries(patch_tokens)
        assignments = torch.cdist(
            patch_tokens.float(),
            centroids.float(),
        ).argmin(dim=2)
        return assignments.long(), centroids

    raise ValueError("Autoencoder does not expose patch-token clustering helpers")


def _expand_centroid_colors_to_tokens(
    centroid_colors: Float[Tensor, "n_clusters 3"],
    num_vis_tokens: int,
    queries_per_cluster: int | None = None,
) -> Float[Tensor, "num_vis_tokens 3"]:
    """Map source-cluster colors onto latent tokens, preserving grouping when possible."""
    num_clusters = centroid_colors.shape[0]
    if num_clusters >= num_vis_tokens:
        return centroid_colors[:num_vis_tokens]

    if queries_per_cluster is not None and num_clusters * queries_per_cluster >= num_vis_tokens:
        return centroid_colors.repeat_interleave(queries_per_cluster, dim=0)[:num_vis_tokens]

    repeat = (num_vis_tokens + num_clusters - 1) // num_clusters
    return centroid_colors.repeat_interleave(repeat, dim=0)[:num_vis_tokens]


class BatchedPerTokenExample(BatchedEvaluationExample):
    index: Integer[Tensor, "batch"]
    frame_rate: Float[Tensor, "batch"]
    video: Float[Tensor, "batch frame channel height width"]


@dataclass(kw_only=True)
class PerTokenVisualizationEvaluationCfg(AutoencodingEvaluationCfg):
    seed: int = 42
    # Optional restriction to specific action classes (case-insensitive), e.g.
    # ["CuttingInKitchen"]. By default one video is drawn per action class, cycling
    # through the shuffled class list, so a single class contributes ~num_samples /
    # num_classes videos. Setting this restricts the draw to the named classes and
    # switches to sampling *without* replacement, so num_samples videos of one class
    # are num_samples distinct videos. Leave as None for the default behaviour.
    actions: list[str] | None = None
    # Chunk size for batching decoder calls.
    decode_chunk_size: int = 8
    # Grid layout columns for per-token ownership grid.
    grid_cols: int = 8
    # Maximum encoded video width/height for ownership-grid outputs.
    max_grid_video_dim: int = 16384
    # Output settings.
    video_format: str = "mp4"
    video_fps: float = 8.0
    # Save per-frame PNGs for original, reconstruction, latent PCA map/overlay,
    # and V-JEPA PCA feature map/overlay when available.
    save_per_frame_pngs: bool = False
    save_ownership_grid: bool = True       # Grid of per-token ownership masks.
    save_combined_map: bool = True         # Combined token color map video.
    save_comparison: bool = True           # comparison panel video(s).
    # Which comparison visualization to save:
    #   "none"               — no comparison video
    #   "random_latent"      — original | recon | random | latent_pca
    #   "random_latent_vjepa"— original | recon | random | latent_pca | vjepa_kmeans_pca
    #   "vjepa_maps_latent"  — original | recon | vjepa_pca | kmeans_pca_colored | latent_pca
    #   "kmeans_latent"      — deprecated alias for "vjepa_maps_latent"
    #   "both"               — save both comparison layouts
    comparison_visualization: Literal[
        "none", "random_latent", "random_latent_vjepa", "vjepa_maps_latent", "kmeans_latent", "both"
    ] = "random_latent_vjepa"
    # Add text title bars above comparison panels.
    add_comparison_titles: bool = True
    comparison_title_height: int = 20
    # K-means iterations for initial cluster map (patch-token space).
    kmeans_iters: int = 10
    # Optional grouped-query visualization: ablate groups of query tokens together
    # (e.g. 4 queries initialized from the same k-means centroid) and treat each
    # group as one "meta-token" for ownership visualization.
    save_grouped_query_comparison: bool = False
    grouped_query_size: int = 4
    # Improve grouped/per-token correspondence in grouped comparison:
    # token random colors inherit group base colors with within-group shades.
    grouped_hierarchical_random_colors: bool = False
    # Draw cluster boundaries on grouped/per-token random overlays.
    grouped_draw_boundaries: bool = False
    grouped_draw_boundaries_on_per_token: bool = False
    grouped_boundary_thickness: int = 1
    grouped_boundary_color: Literal["white", "black"] = "white"
    # Robustness knobs for boundary extraction.
    grouped_boundary_min_disagree_neighbors: int = 2
    grouped_boundary_downsample_factor: int = 2
    # Blend ratio for overlay: 0 = video only, 1 = token color only.
    overlay_alpha: float = 0.55
    # Number of trailing tokens to exclude from visualizations (e.g. additional learnable tokens).
    exclude_last_n_tokens: int = 0
    # Color assignment mode:
    #   "latent_pca"       — PCA on encoder latent features (default).
    #   "vjepa_kmeans_pca" — PCA on V-JEPA2 patch features, centroids projected
    #                        into that space to determine token colors.
    color_mode: Literal["latent_pca", "vjepa_kmeans_pca"] = "latent_pca"


class PerTokenVisualizationOutput(EvaluationOutput):
    original: NotRequired[Float[Tensor, "batch frame channels height width"]]
    full_reconstruction: NotRequired[
        Float[Tensor, "batch frame channels height width"]
    ]
    # Per-pixel token ownership index: (B, F, H, W)
    ownership: NotRequired[Integer[Tensor, "batch frame height width"]]
    # Encoder latent features for PCA-based coloring: (B, K, D).
    latent: NotRequired[Float[Tensor, "batch num_tokens d_latent"]]
    # Number of tokens (excluding additional tokens).
    num_vis_tokens: NotRequired[int]
    # Total number of tokens (including additional tokens).
    num_total_tokens: NotRequired[int]
    # V-JEPA2 patch tokens for vjepa_kmeans_pca color mode: (B, N_patches, D).
    vjepa_patches: NotRequired[Float[Tensor, "batch n_patches d"]]
    # K-means centroids for vjepa_kmeans_pca color mode: (B, K_clusters, D).
    kmeans_centroids: NotRequired[Float[Tensor, "batch n_clusters d"]]
    # Per-token colors derived from model-space patch clustering: (B, K_vis, 3).
    vjepa_token_colors: NotRequired[Float[Tensor, "batch num_tokens 3"]]
    # V-JEPA patch-token PCA feature map, upsampled to video resolution: (B, F, 3, H, W)
    vjepa_pca_feature_map: NotRequired[Float[Tensor, "batch frame 3 height width"]]
    # K-means cluster map with centroid colors from patch-token PCA space: (B, F, 3, H, W)
    vjepa_kmeans_cluster_map: NotRequired[Float[Tensor, "batch frame 3 height width"]]
    # Grouped-query ownership map (group ablation argmax): (B, F, H, W)
    grouped_ownership: NotRequired[Integer[Tensor, "batch frame height width"]]
    # Number of grouped "meta-tokens".
    num_grouped_tokens: NotRequired[int]


@register_autoencoding_evaluation(
    "per_token_visualization", PerTokenVisualizationEvaluationCfg
)
class PerTokenVisualizationEvaluation(
    AutoencodingEvaluation[
        PerTokenVisualizationEvaluationCfg,
        BatchedPerTokenExample,
        PerTokenVisualizationOutput,
    ]
):
    def __init__(
        self,
        cfg: PerTokenVisualizationEvaluationCfg,
        tag: str,
        dataset: Dataset,
        modality: Modality,
        deterministic: bool = True,
    ) -> None:
        super().__init__(cfg, tag, dataset, modality, deterministic)
        self._logged_samples = 0
        rng = np.random.default_rng(self.cfg.seed)
        selected = self._select_unique_classes(dataset, rng)
        self._selected_indices: set[int] = set(selected)
        self.current_subset_indices = sorted(selected)

    def _select_unique_classes(
        self, dataset: Dataset, rng: np.random.Generator
    ) -> list[int]:
        n = self.cfg.num_samples
        if not hasattr(dataset, "annotations"):
            replace = n > len(dataset)
            return rng.choice(len(dataset), size=n, replace=replace).tolist()
        annotations = dataset.annotations
        n_annotations = len(annotations)
        action_to_positions: dict[str, list[int]] = {}
        for pos in range(len(dataset)):
            raw_idx = dataset.indices[pos] if dataset.indices is not None else pos
            if raw_idx >= n_annotations:
                continue
            action = str(annotations.iloc[raw_idx]["action"])
            action_to_positions.setdefault(action, []).append(pos)
        if not action_to_positions:
            replace = n > len(dataset)
            return rng.choice(len(dataset), size=n, replace=replace).tolist()

        if self.cfg.actions:
            wanted = {str(action).lower() for action in self.cfg.actions}
            restricted = {
                action: positions
                for action, positions in action_to_positions.items()
                if action.lower() in wanted
            }
            if not restricted:
                raise ValueError(
                    f"actions={list(self.cfg.actions)} match no action class in the "
                    f"evaluation dataset; available classes include "
                    f"{sorted(action_to_positions)[:8]}"
                )
            available = sum(len(positions) for positions in restricted.values())
            if n > available:
                raise ValueError(
                    f"num_samples {n} exceeds the {available} video(s) available for "
                    f"actions={sorted(restricted)}"
                )
            action_to_positions = restricted

        actions = list(action_to_positions.keys())
        rng.shuffle(actions)
        selected: list[int] = []

        if self.cfg.actions:
            # Restricted to explicit classes: draw distinct videos, so asking for N
            # samples of one class yields N different videos rather than N draws with
            # replacement (which collapse in self._selected_indices).
            pools = {action: list(positions) for action, positions in action_to_positions.items()}
            for positions in pools.values():
                rng.shuffle(positions)
            cursor = 0
            while len(selected) < n:
                action = actions[cursor % len(actions)]
                cursor += 1
                if pools[action]:
                    selected.append(pools[action].pop())
            return selected

        # Cycle through actions if num_videos exceeds unique classes.
        for i in range(n):
            action = actions[i % len(actions)]
            candidates = action_to_positions[action]
            selected.append(candidates[rng.choice(len(candidates))])
        return selected

    def resample_subset(self, epoch: int | None = None) -> None:
        if hasattr(self, "_selected_indices"):
            self.current_subset_indices = sorted(self._selected_indices)
        else:
            super().resample_subset(epoch)

    @property
    def num_log_samples(self) -> int:
        return self.cfg.num_samples

    @staticmethod
    def get_batch_size(batch: BatchedPerTokenExample) -> int:
        return batch["index"].size(0)

    def _filter_batch_to_selected(
        self, batch: BatchedPerTokenExample,
    ) -> BatchedPerTokenExample | None:
        keep = [
            i for i, idx in enumerate(batch["index"].tolist())
            if idx in self._selected_indices
        ]
        if not keep:
            return None
        return BatchedPerTokenExample(
            name=[batch["name"][i] for i in keep],
            index=batch["index"][keep],
            frame_rate=batch["frame_rate"][keep],
            video=batch["video"][keep],
        )

    # ------------------------------------------------------------------
    #  Decode helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _decode_masked(
        self,
        model: AutoencoderModelWrapper,
        latent: Float[Tensor, "batch n_tokens d_latent"],
    ) -> Float[Tensor, "batch n_tokens frame channel height width"]:
        """Decode with each token zeroed one-at-a-time, return all results."""
        B, K, D = latent.shape
        chunk_size = max(1, self.cfg.decode_chunk_size)
        all_decoded: list[Tensor] = []

        for chunk_start in range(0, K, chunk_size):
            chunk_end = min(chunk_start + chunk_size, K)
            chunk_len = chunk_end - chunk_start

            latent_chunk = (
                latent.unsqueeze(1)
                .expand(B, chunk_len, K, D)
                .clone()
            )

            for j in range(chunk_len):
                k = chunk_start + j
                latent_chunk[:, j, k, :] = 0.0

            latent_flat = rearrange(latent_chunk, "b m n d -> (b m) n d")
            decoded = model.decode(
                EncoderOutput(
                    latent=latent_flat,
                    latent_dist=None,
                    trajectory_id=None,
                    video_id=None,
                )
            )
            decoded = rearrange(
                decoded, "(b m) c f h w -> b m f c h w", b=B, m=chunk_len,
            )
            all_decoded.append(decoded)

        return torch.cat(all_decoded, dim=1)

    @torch.no_grad()
    def _decode_group_masked(
        self,
        model: AutoencoderModelWrapper,
        latent: Float[Tensor, "batch n_tokens d_latent"],
        groups: list[list[int]],
    ) -> Float[Tensor, "batch n_groups frame channel height width"]:
        """Decode with each token group zeroed one-at-a-time."""
        B, K, D = latent.shape
        G = len(groups)
        chunk_size = max(1, self.cfg.decode_chunk_size)
        all_decoded: list[Tensor] = []

        for chunk_start in range(0, G, chunk_size):
            chunk_end = min(chunk_start + chunk_size, G)
            chunk_len = chunk_end - chunk_start

            latent_chunk = (
                latent.unsqueeze(1)
                .expand(B, chunk_len, K, D)
                .clone()
            )

            for j in range(chunk_len):
                token_group = groups[chunk_start + j]
                if token_group:
                    idx = torch.as_tensor(
                        token_group,
                        device=latent.device,
                        dtype=torch.long,
                    )
                    latent_chunk[:, j, idx, :] = 0.0

            latent_flat = rearrange(latent_chunk, "b m n d -> (b m) n d")
            decoded = model.decode(
                EncoderOutput(
                    latent=latent_flat,
                    latent_dist=None,
                    trajectory_id=None,
                    video_id=None,
                )
            )
            decoded = rearrange(
                decoded,
                "(b m) c f h w -> b m f c h w",
                b=B,
                m=chunk_len,
            )
            all_decoded.append(decoded)

        return torch.cat(all_decoded, dim=1)

    # ------------------------------------------------------------------
    #  Evaluate
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(
        self,
        model: AutoencoderModelWrapper,
        batch: BatchedPerTokenExample,
        batch_idx: int,
        return_sample: bool = True,
    ) -> PerTokenVisualizationOutput:
        video = batch["video"]
        original = self.dataset.denormalize_modality(video.clone(), self.modality)

        video_model = rearrange(video, "b f c h w -> b c f h w")
        encoder_output = model.encode(
            video_model,
            deterministic=True,
            kmeans_deterministic=True,
        )

        latent = encoder_output.latent
        if latent is None and encoder_output.latent_dist is not None:
            latent = encoder_output.latent_dist.mean
        if latent is None:
            raise ValueError("Encoder output has neither latent nor latent_dist")

        # Full reconstruction.
        full_recon = model.decode(encoder_output)
        full_recon = rearrange(full_recon, "b c f h w -> b f c h w")
        full_recon_dn = self.dataset.denormalize_modality(full_recon.clone(), self.modality)

        B, K = latent.shape[0], latent.shape[1]

        # Token masking: zero one token, decode the rest.
        masked_raw = self._decode_masked(model, latent)
        masked_dn = self.dataset.denormalize_modality(
            rearrange(masked_raw, "b k f c h w -> (b k) f c h w").clone(),
            self.modality,
        )
        masked_dn = rearrange(masked_dn, "(b k) f c h w -> b k f c h w", b=B, k=K)

        # Per-pixel L2 error per token ablation: (B, K, F, H, W).
        l2 = torch.linalg.norm(masked_dn - full_recon_dn.unsqueeze(1), dim=3)

        # Ownership: token whose ablation caused the largest error at each pixel.
        # Exclude trailing additional tokens before computing ownership.
        K_vis = K - self.cfg.exclude_last_n_tokens
        ownership = l2[:, :K_vis].argmax(dim=1)  # (B, F, H, W)

        # ------- Object-centricity metrics -------
        oc_metrics = _compute_object_centricity_metrics(ownership, K_vis)

        # Semantic coherence (requires V-JEPA2 model).
        ae = model.autoencoder
        has_vjepa_features = hasattr(ae, "_encode_with_vjepa")
        has_vjepa_kmeans = has_vjepa_features and (
            hasattr(ae, "_kmeans_with_assignments")
            or hasattr(ae, "_kmeans_init_queries")
        )
        _cached_patch_tokens = None
        if has_vjepa_features:
            _cached_patch_tokens = ae._encode_with_vjepa(video_model)
            _, _, Fr, H_vid, W_vid = video_model.shape
            sc_metrics = _compute_semantic_coherence(
                ownership,
                _cached_patch_tokens,
                K_vis,
                vjepa_token_t=ae.vjepa_token_t,
                vjepa_token_h=ae.vjepa_token_h,
                vjepa_token_w=ae.vjepa_token_w,
                frame_num=Fr,
                height=H_vid,
                width=W_vid,
            )
            oc_metrics.update(sc_metrics)

        all_metrics = {k: v.detach() for k, v in oc_metrics.items()}

        out = PerTokenVisualizationOutput(
            key=self.tag, names=batch["name"], metrics=all_metrics,
        )
        if return_sample:
            out["original"] = original
            out["full_reconstruction"] = full_recon_dn
            out["ownership"] = ownership
            out["latent"] = latent
            out["num_vis_tokens"] = K_vis
            out["num_total_tokens"] = K

            # Extract V-JEPA2 feature maps when the model exposes them.
            if has_vjepa_features:
                patch_tokens = (
                    _cached_patch_tokens
                    if _cached_patch_tokens is not None
                    else ae._encode_with_vjepa(video_model)
                )
                out["vjepa_patches"] = patch_tokens

                Tp = ae.vjepa_token_t
                Hp = ae.vjepa_token_h
                Wp = ae.vjepa_token_w
                _, _, Fr, H, W = video_model.shape

                pca_maps: list[Tensor] = []
                vjepa_token_colors: list[Tensor] = []
                cluster_maps: list[Tensor] = []

                patch_assign = None
                centroids = None
                if has_vjepa_kmeans:
                    patch_assign, centroids = _cluster_patch_tokens_with_model(
                        ae,
                        patch_tokens,
                    )
                    out["kmeans_centroids"] = centroids

                for b in range(B):
                    tokens_b = patch_tokens[b]  # (N, D)

                    # V-JEPA PCA feature map.
                    patch_colors, mean, Vh, mins, span = _pca_patch_colors(tokens_b)
                    patch_rgb = patch_colors.reshape(Tp, Hp, Wp, 3)
                    patch_rgb = rearrange(patch_rgb, "t h w c -> 1 c t h w")
                    pca_map = F.interpolate(
                        patch_rgb,
                        size=(Fr, H, W),
                        mode="trilinear",
                        align_corners=False,
                    ).squeeze(0)
                    pca_maps.append(rearrange(pca_map, "c f h w -> f c h w"))

                    if has_vjepa_kmeans and patch_assign is not None and centroids is not None:
                        assign_b = patch_assign[b]
                        centroids_b = centroids[b]
                        centroid_colors = _project_centroids_pca(
                            centroids_b,
                            mean,
                            Vh,
                            mins,
                            span,
                        )
                        vjepa_token_colors.append(
                            _expand_centroid_colors_to_tokens(
                                centroid_colors,
                                K_vis,
                                getattr(ae, "queries_per_cluster", None),
                            )
                        )
                        cluster_rgb = centroid_colors[assign_b].reshape(Tp, Hp, Wp, 3)
                        cluster_rgb = rearrange(cluster_rgb, "t h w c -> 1 c t h w")
                        cluster_map = F.interpolate(
                            cluster_rgb,
                            size=(Fr, H, W),
                            mode="nearest",
                        ).squeeze(0)
                        cluster_maps.append(rearrange(cluster_map, "c f h w -> f c h w"))

                out["vjepa_pca_feature_map"] = torch.stack(pca_maps, dim=0)
                if vjepa_token_colors:
                    out["vjepa_token_colors"] = torch.stack(vjepa_token_colors, dim=0)
                if cluster_maps:
                    out["vjepa_kmeans_cluster_map"] = torch.stack(cluster_maps, dim=0)

            if self.cfg.save_grouped_query_comparison:
                group_size = max(1, self.cfg.grouped_query_size)
                token_groups = [
                    list(range(s, min(s + group_size, K_vis)))
                    for s in range(0, K_vis, group_size)
                ]
                grouped_raw = self._decode_group_masked(model, latent, token_groups)
                grouped_dn = self.dataset.denormalize_modality(
                    rearrange(grouped_raw, "b g f c h w -> (b g) f c h w").clone(),
                    self.modality,
                )
                grouped_dn = rearrange(
                    grouped_dn,
                    "(b g) f c h w -> b g f c h w",
                    b=B,
                    g=len(token_groups),
                )
                grouped_l2 = torch.linalg.norm(
                    grouped_dn - full_recon_dn.unsqueeze(1),
                    dim=3,
                )
                grouped_ownership = grouped_l2.argmax(dim=1)  # (B, F, H, W)
                out["grouped_ownership"] = grouped_ownership
                out["num_grouped_tokens"] = len(token_groups)

        return out

    # ------------------------------------------------------------------
    #  Save
    # ------------------------------------------------------------------

    def _resolve_grid_cols(
        self,
        num_panels: int,
        panel_height: int,
        panel_width: int,
        preferred_cols: int,
        gap: int = 2,
    ) -> int | None:
        """Choose grid columns that keep the rendered ownership grid encodable."""
        cols = max(1, min(preferred_cols, num_panels))
        max_dim = self.cfg.max_grid_video_dim
        if max_dim <= 0:
            return cols

        max_cols = max(1, (max_dim + gap) // (panel_width + gap))
        max_rows = max(1, (max_dim + gap) // (panel_height + gap))
        min_cols = max(1, (num_panels + max_rows - 1) // max_rows)

        if min_cols > max_cols:
            logger.warning(
                "Skipping ownership grid for %s panels of size %sx%s: no layout fits within %s px.",
                num_panels,
                panel_width,
                panel_height,
                max_dim,
            )
            return None

        fitted_cols = min(max(cols, min_cols), max_cols)
        if fitted_cols != cols:
            logger.info(
                "Adjusted ownership grid columns from %s to %s to satisfy max video dimension %s.",
                cols,
                fitted_cols,
                max_dim,
            )
        return fitted_cols

    def _make_grid(
        self,
        frames_list: list[Float[Tensor, "frame channel height width"]],
        cols: int,
    ) -> Float[Tensor, "1 frame channel grid_h grid_w"]:
        """Arrange a list of (F, C, H, W) tensors into a grid video."""
        K = len(frames_list)
        rows = (K + cols - 1) // cols
        Fr, C, H, W = frames_list[0].shape
        # Pad to fill grid.
        while len(frames_list) < rows * cols:
            frames_list.append(torch.ones(Fr, C, H, W, device=frames_list[0].device))
        row_videos = []
        for r in range(rows):
            row_panels = [frames_list[r * cols + c].unsqueeze(0) for c in range(cols)]
            row_videos.append(hcat(*row_panels, gap=2))
        return vcat(*row_videos, gap=2)

    def _render_panel_title(
        self,
        title: str,
        panel_width: int,
        height: int,
        device: torch.device,
    ) -> Float[Tensor, "3 height panel_width"]:
        img = Image.new("RGB", (panel_width, height), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        horizontal_padding = 6
        vertical_padding = 2
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

        def _load_font(size: int):
            try:
                return ImageFont.truetype(font_path, size)
            except OSError:
                return ImageFont.load_default()

        max_font_size = max(8, height - 2 * vertical_padding)
        font = _load_font(max_font_size)
        bbox = draw.textbbox((0, 0), title, font=font)

        while (
            (bbox[2] - bbox[0] > max(1, panel_width - 2 * horizontal_padding)
             or bbox[3] - bbox[1] > max(1, height - 2 * vertical_padding))
            and max_font_size > 8
        ):
            max_font_size -= 1
            font = _load_font(max_font_size)
            bbox = draw.textbbox((0, 0), title, font=font)

        # If even the minimum font size is too wide, clip with ellipsis so the
        # title bar remains readable instead of drawing past the panel boundary.
        if bbox[2] - bbox[0] > max(1, panel_width - 2 * horizontal_padding):
            ellipsis = "..."
            clipped = title
            while clipped:
                candidate = clipped + ellipsis
                candidate_bbox = draw.textbbox((0, 0), candidate, font=font)
                if candidate_bbox[2] - candidate_bbox[0] <= max(1, panel_width - 2 * horizontal_padding):
                    title = candidate
                    bbox = candidate_bbox
                    break
                clipped = clipped[:-1]
            else:
                title = ellipsis
                bbox = draw.textbbox((0, 0), title, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        x = max(0, (panel_width - tw) // 2)
        y = max(0, (height - th) // 2)
        draw.text((x, y), title, fill=(0, 0, 0), font=font)
        arr = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        return arr.to(device)

    def _add_panel_title(
        self,
        panel: Float[Tensor, "batch frame channel height width"],
        title: str,
    ) -> Float[Tensor, "batch frame channel titled_height width"]:
        if not self.cfg.add_comparison_titles:
            return panel
        B, Fr, C, _, W = panel.shape
        title_bar = self._render_panel_title(
            title,
            panel_width=W,
            height=self.cfg.comparison_title_height,
            device=panel.device,
        )
        title_frames = title_bar.view(1, 1, C, title_bar.shape[1], W).expand(B, Fr, C, -1, -1)
        return vcat(title_frames, panel, gap=2)

    def _boundary_mask(
        self,
        ownership: Integer[Tensor, "frame height width"],
        thickness: int,
    ) -> Tensor:
        Fr, H, W = ownership.shape
        ds = max(1, self.cfg.grouped_boundary_downsample_factor)

        own = ownership
        if ds > 1:
            own = (
                F.interpolate(
                    ownership.float().unsqueeze(1),
                    size=(max(1, H // ds), max(1, W // ds)),
                    mode="nearest",
                )
                .squeeze(1)
                .long()
            )

        disagree = torch.zeros_like(own, dtype=torch.int32)
        disagree[:, 1:, :] += (own[:, 1:, :] != own[:, :-1, :]).int()
        disagree[:, :-1, :] += (own[:, :-1, :] != own[:, 1:, :]).int()
        disagree[:, :, 1:] += (own[:, :, 1:] != own[:, :, :-1]).int()
        disagree[:, :, :-1] += (own[:, :, :-1] != own[:, :, 1:]).int()
        min_disagree = max(1, self.cfg.grouped_boundary_min_disagree_neighbors)
        edges = disagree >= min_disagree

        if ds > 1:
            edges = (
                F.interpolate(
                    edges.float().unsqueeze(1),
                    size=(H, W),
                    mode="nearest",
                )
                .squeeze(1)
                > 0
            )

        if thickness <= 1:
            return edges
        e = edges.float().unsqueeze(1)
        k = 2 * thickness - 1
        e = torch.nn.functional.max_pool2d(e, kernel_size=k, stride=1, padding=thickness - 1)
        return e.squeeze(1) > 0

    def _overlay_boundaries(
        self,
        image: Float[Tensor, "frame channel height width"],
        ownership: Integer[Tensor, "frame height width"],
    ) -> Float[Tensor, "frame channel height width"]:
        if not self.cfg.grouped_draw_boundaries:
            return image
        mask = self._boundary_mask(ownership, max(1, self.cfg.grouped_boundary_thickness))
        if self.cfg.grouped_boundary_color == "black":
            boundary_color = torch.zeros(3, device=image.device, dtype=image.dtype)
        else:
            boundary_color = torch.ones(3, device=image.device, dtype=image.dtype)
        boundary = boundary_color.view(1, 3, 1, 1).expand_as(image)
        return torch.where(mask.unsqueeze(1), boundary, image)

    def _save_frame_sequence(
        self,
        frames: Float[Tensor, "frame channel height width"],
        output_dir: Path,
    ) -> None:
        frames_np = prep_images(frames)
        num_digits = max(4, len(str(max(0, frames_np.shape[0] - 1))))
        for frame_idx, frame in enumerate(frames_np):
            save_image(frame, output_dir / f"frame_{frame_idx:0{num_digits}d}.png")

    def save_sample(
        self,
        batch: BatchedPerTokenExample,
        eval_out: PerTokenVisualizationOutput,
        num_to_save: int,
    ) -> None:
        if num_to_save <= 0 or "original" not in eval_out:
            return

        output_path = self.output_path / Path(eval_out["key"]) / "per_token_vis"
        output_path.mkdir(parents=True, exist_ok=True)

        names = eval_out["names"][:num_to_save]
        fps_list = batch["frame_rate"][:num_to_save].tolist()
        originals = eval_out["original"][:num_to_save]
        full_recons = eval_out["full_reconstruction"][:num_to_save]
        ownership_all = eval_out["ownership"][:num_to_save]
        latent_all = eval_out["latent"][:num_to_save]
        has_vjepa_features = "vjepa_pca_feature_map" in eval_out
        has_vjepa_kmeans = "vjepa_token_colors" in eval_out and "vjepa_kmeans_cluster_map" in eval_out
        vjepa_pca_maps_all = eval_out["vjepa_pca_feature_map"][:num_to_save] if has_vjepa_features else None
        vjepa_kmeans_maps_all = eval_out["vjepa_kmeans_cluster_map"][:num_to_save] if has_vjepa_kmeans else None
        vjepa_token_colors_all = eval_out["vjepa_token_colors"][:num_to_save] if has_vjepa_kmeans else None
        grouped_ownership_all = (
            eval_out["grouped_ownership"][:num_to_save]
            if "grouped_ownership" in eval_out
            else None
        )
        num_grouped_tokens = eval_out["num_grouped_tokens"] if "num_grouped_tokens" in eval_out else None
        K_vis = eval_out["num_vis_tokens"]
        fmt = self.cfg.video_format
        cols = self.cfg.grid_cols
        comparison_mode = (
            "none" if not self.cfg.save_comparison else self.cfg.comparison_visualization
        )
        if comparison_mode == "kmeans_latent":
            comparison_mode = "vjepa_maps_latent"

        for i, name in enumerate(names):
            fps = fps_list[i]
            safe_name = Path(name).stem
            sample_dir = output_path / safe_name
            sample_dir.mkdir(parents=True, exist_ok=True)

            orig = originals[i]                # (F, C, H, W)
            recon = full_recons[i]             # (F, C, H, W)
            ownership = ownership_all[i]       # (F, H, W)
            vjepa_pca_map = vjepa_pca_maps_all[i] if vjepa_pca_maps_all is not None else None
            vjepa_kmeans_map = vjepa_kmeans_maps_all[i] if vjepa_kmeans_maps_all is not None else None
            F, H, W = ownership.shape

            # Compute colors for both modes.
            latent_colors = _pca_token_colors(latent_all[i, :K_vis])
            latent_colors = latent_colors.to(ownership.device)

            if vjepa_token_colors_all is not None:
                vjepa_colors = vjepa_token_colors_all[i].to(ownership.device)
            else:
                vjepa_colors = latent_colors

            # Select primary colors for grid / combined map outputs.
            colors = vjepa_colors if self.cfg.color_mode == "vjepa_kmeans_pca" else latent_colors

            alpha = self.cfg.overlay_alpha
            flat = ownership.reshape(-1)

            # Build combined overlay for the primary color mode.
            combined_map = colors[flat].reshape(F, H, W, 3)
            combined_map = rearrange(combined_map, "f h w c -> f c h w")
            combined_overlay = ((1 - alpha) * recon + alpha * combined_map).clamp(0.0, 1.0)

            latent_map = None
            latent_overlay = None
            vjepa_pca_overlay = None
            if self.cfg.save_per_frame_pngs or comparison_mode != "none":
                latent_map = latent_colors[flat].reshape(F, H, W, 3)
                latent_map = rearrange(latent_map, "f h w c -> f c h w")
                latent_overlay = ((1 - alpha) * recon + alpha * latent_map).clamp(0.0, 1.0)
            if self.cfg.save_per_frame_pngs and vjepa_pca_map is not None:
                vjepa_pca_overlay = ((1 - alpha) * orig + alpha * vjepa_pca_map).clamp(0.0, 1.0)

            if self.cfg.save_per_frame_pngs:
                self._save_frame_sequence(orig, sample_dir / "original_frames")
                self._save_frame_sequence(recon, sample_dir / "reconstruction_frames")
                if latent_map is not None and latent_overlay is not None:
                    self._save_frame_sequence(latent_map, sample_dir / "latent_pca_frames")
                    self._save_frame_sequence(
                        latent_overlay,
                        sample_dir / "latent_pca_overlay_frames",
                    )
                if vjepa_pca_map is not None and vjepa_pca_overlay is not None:
                    self._save_frame_sequence(
                        vjepa_pca_map,
                        sample_dir / "vjepa_pca_frames",
                    )
                    self._save_frame_sequence(
                        vjepa_pca_overlay,
                        sample_dir / "vjepa_pca_overlay_frames",
                    )

            # Grid of per-token ownership masks overlaid on the video.
            # Owned pixels: blend video with token color. Other pixels: dimmed video.
            if self.cfg.save_ownership_grid:
                token_panels: list[Tensor] = []
                for k in range(K_vis):
                    mask = (ownership == k).unsqueeze(1)  # (F, 1, H, W)
                    color_k = colors[k].view(1, 3, 1, 1).expand(F, 3, H, W)
                    # Owned region: blend reconstruction with token color.
                    highlighted = (1 - alpha) * recon + alpha * color_k
                    # Non-owned region: dimmed grayscale reconstruction.
                    gray = recon.mean(dim=1, keepdim=True).expand_as(recon) * 0.4
                    panel = torch.where(mask, highlighted, gray).clamp(0.0, 1.0)
                    token_panels.append(panel)
                resolved_cols = self._resolve_grid_cols(
                    num_panels=len(token_panels),
                    panel_height=H,
                    panel_width=W,
                    preferred_cols=cols,
                )
                if resolved_cols is not None:
                    grid = self._make_grid(token_panels, resolved_cols)
                    grid_np = prep_videos(grid)[0]
                    save_video(grid_np, sample_dir / f"ownership_grid.{fmt}", fps=fps)

            if self.cfg.save_combined_map:
                map_np = prep_videos(combined_overlay.unsqueeze(0))[0]
                save_video(map_np, sample_dir / f"combined_token_map.{fmt}", fps=fps)

            if comparison_mode != "none":
                # Random colors (deterministic per sample).
                rng = torch.Generator(device="cpu")
                rng.manual_seed(self.cfg.seed + i)
                random_colors = torch.rand(K_vis, 3, generator=rng).to(ownership.device)
                random_map = random_colors[flat].reshape(F, H, W, 3)
                random_map = rearrange(random_map, "f h w c -> f c h w")
                random_overlay = ((1 - alpha) * recon + alpha * random_map).clamp(0.0, 1.0)

                vjepa_map = vjepa_colors[flat].reshape(F, H, W, 3)
                vjepa_map = rearrange(vjepa_map, "f h w c -> f c h w")
                vjepa_overlay = ((1 - alpha) * recon + alpha * vjepa_map).clamp(0.0, 1.0)

                # original | recon | random overlay | latent_pca overlay [| vjepa_kmeans_pca overlay]
                if comparison_mode in ("random_latent", "random_latent_vjepa", "both"):
                    p_orig = self._add_panel_title(orig.unsqueeze(0), "Original")
                    p_recon = self._add_panel_title(recon.unsqueeze(0), "Recon")
                    p_random = self._add_panel_title(random_overlay.unsqueeze(0), "Random Overlay")
                    p_latent = self._add_panel_title(latent_overlay.unsqueeze(0), "Latent PCA Overlay")
                    panels = [p_orig, p_recon, p_random, p_latent]
                    if comparison_mode in ("random_latent_vjepa", "both") and has_vjepa_kmeans:
                        p_vjepa = self._add_panel_title(vjepa_overlay.unsqueeze(0), "V-JEPA KMeans PCA Overlay")
                        panels.append(p_vjepa)
                    comp = hcat(*panels, gap=2)
                    comp_np = prep_videos(comp)[0]
                    filename = (
                        f"comparison_random_latent_vjepa.{fmt}"
                        if comparison_mode == "both"
                        else f"comparison.{fmt}"
                    )
                    save_video(comp_np, sample_dir / filename, fps=fps)

                # original | recon | vjepa pca feature map | kmeans cluster map (pca-colored) | latent_pca overlay
                if comparison_mode in ("vjepa_maps_latent", "both") and has_vjepa_features and has_vjepa_kmeans:
                    p_orig = self._add_panel_title(orig.unsqueeze(0), "Original")
                    p_recon = self._add_panel_title(recon.unsqueeze(0), "Recon")
                    p_vjepa_pca = self._add_panel_title(vjepa_pca_map.unsqueeze(0), "V-JEPA PCA Feature Map")
                    p_kmeans = self._add_panel_title(vjepa_kmeans_map.unsqueeze(0), "KMeans Cluster (PCA Colored)")
                    p_latent = self._add_panel_title(latent_overlay.unsqueeze(0), "Latent PCA Overlay")
                    panels = [
                        p_orig,
                        p_recon,
                        p_vjepa_pca,
                        p_kmeans,
                        p_latent,
                    ]
                    comp = hcat(*panels, gap=2)
                    comp_np = prep_videos(comp)[0]
                    filename = (
                        f"comparison_kmeans_latent.{fmt}"
                        if comparison_mode == "both"
                        else f"comparison.{fmt}"
                    )
                    save_video(comp_np, sample_dir / filename, fps=fps)

            if (
                self.cfg.save_grouped_query_comparison
                and grouped_ownership_all is not None
                and num_grouped_tokens is not None
            ):
                grouped_ownership = grouped_ownership_all[i]  # (F, H, W)
                group_size = max(1, self.cfg.grouped_query_size)
                grouped_latent = []
                for s in range(0, K_vis, group_size):
                    e = min(s + group_size, K_vis)
                    grouped_latent.append(latent_all[i, s:e].mean(dim=0))
                grouped_latent_tensor = torch.stack(grouped_latent, dim=0)
                grouped_colors = _pca_token_colors(grouped_latent_tensor).to(ownership.device)

                flat_group = grouped_ownership.reshape(-1)
                grouped_map = grouped_colors[flat_group].reshape(F, H, W, 3)
                grouped_map = rearrange(grouped_map, "f h w c -> f c h w")
                grouped_overlay = ((1 - alpha) * recon + alpha * grouped_map).clamp(0.0, 1.0)

                # Random coloring for grouped clusters (deterministic per sample).
                rng_group = torch.Generator(device="cpu")
                rng_group.manual_seed(self.cfg.seed + 10_000 + i)
                grouped_random_colors = torch.rand(
                    num_grouped_tokens,
                    3,
                    generator=rng_group,
                ).to(ownership.device)
                grouped_random_map = grouped_random_colors[flat_group].reshape(F, H, W, 3)
                grouped_random_map = rearrange(grouped_random_map, "f h w c -> f c h w")
                grouped_random_overlay = (
                    (1 - alpha) * recon + alpha * grouped_random_map
                ).clamp(0.0, 1.0)

                # Per-token random overlay (non-grouped) for direct comparison.
                if self.cfg.grouped_hierarchical_random_colors:
                    token_indices = torch.arange(K_vis, device=ownership.device)
                    group_ids = torch.div(token_indices, group_size, rounding_mode="floor").clamp(max=num_grouped_tokens - 1)
                    within = token_indices % group_size
                    shade_steps = torch.linspace(0.7, 1.15, steps=group_size, device=ownership.device)
                    shade = shade_steps[within].unsqueeze(1)
                    token_random_colors = (grouped_random_colors[group_ids] * shade).clamp(0.0, 1.0)
                else:
                    rng_token = torch.Generator(device="cpu")
                    rng_token.manual_seed(self.cfg.seed + i)
                    token_random_colors = torch.rand(K_vis, 3, generator=rng_token).to(ownership.device)
                token_random_map = token_random_colors[flat].reshape(F, H, W, 3)
                token_random_map = rearrange(token_random_map, "f h w c -> f c h w")
                token_random_overlay = (
                    (1 - alpha) * recon + alpha * token_random_map
                ).clamp(0.0, 1.0)

                grouped_overlay = self._overlay_boundaries(grouped_overlay, grouped_ownership)
                grouped_random_overlay = self._overlay_boundaries(grouped_random_overlay, grouped_ownership)
                if self.cfg.grouped_draw_boundaries_on_per_token:
                    token_random_overlay = self._overlay_boundaries(token_random_overlay, ownership)

                p_orig = self._add_panel_title(orig.unsqueeze(0), "Original")
                p_recon = self._add_panel_title(recon.unsqueeze(0), "Recon")
                p_group_overlay = self._add_panel_title(
                    grouped_overlay.unsqueeze(0),
                    "Grouped Overlay PCA",
                )
                p_group_random_overlay = self._add_panel_title(
                    grouped_random_overlay.unsqueeze(0),
                    "Grouped Overlay Random",
                )
                p_token_random_overlay = self._add_panel_title(
                    token_random_overlay.unsqueeze(0),
                    "Overlay Random (Per Token)",
                )

                grouped_comp = hcat(
                    p_orig,
                    p_recon,
                    p_group_overlay,
                    p_group_random_overlay,
                    p_token_random_overlay,
                    gap=2,
                )
                grouped_comp_np = prep_videos(grouped_comp)[0]
                save_video(
                    grouped_comp_np,
                    sample_dir / f"comparison_grouped_queries.{fmt}",
                    fps=fps,
                )

    # ------------------------------------------------------------------
    #  Lightning hooks
    # ------------------------------------------------------------------

    def _consume_log_budget(self, batch_size: int) -> int:
        remaining = self.num_log_samples - self._logged_samples
        return min(batch_size, remaining) if remaining > 0 else 0

    def _save_metrics_summary(self, eval_out: PerTokenVisualizationOutput) -> None:
        """Append per-batch metrics to a JSON-lines file for easy aggregation."""
        if "metrics" not in eval_out or not eval_out["metrics"]:
            return
        output_path = self.output_path / Path(eval_out["key"])
        output_path.mkdir(parents=True, exist_ok=True)
        summary_path = output_path / "object_centricity_metrics.jsonl"
        record = {
            "names": eval_out["names"],
            **{k: float(v) for k, v in eval_out["metrics"].items()},
        }
        with open(summary_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        logger.info(
            "Object-centricity metrics: %s",
            {k: f"{float(v):.4f}" for k, v in eval_out["metrics"].items()},
        )

    def validate(
        self,
        model: AutoencoderModelWrapper,
        batch: BatchedPerTokenExample,
        batch_idx: int,
    ) -> None:
        batch = self._filter_batch_to_selected(batch)
        if batch is None:
            return
        num_to_save = self._consume_log_budget(self.get_batch_size(batch))
        if num_to_save == 0:
            return
        eval_out = self.evaluate(model, batch, batch_idx, return_sample=True)
        eval_out["key"] = f"val/{self.tag}"
        batch_size = self.get_batch_size(batch)
        self.log_metrics(model, eval_out, batch_size)
        if model.global_rank == 0:
            self.save_sample(batch, eval_out, num_to_save)
            self._save_metrics_summary(eval_out)
        self._logged_samples += num_to_save

    def test(
        self,
        model: AutoencoderModelWrapper,
        batch: BatchedPerTokenExample,
        batch_idx: int,
    ) -> None:
        batch = self._filter_batch_to_selected(batch)
        if batch is None:
            return
        num_to_save = self._consume_log_budget(self.get_batch_size(batch))
        if num_to_save == 0:
            return
        eval_out = self.evaluate(model, batch, batch_idx, return_sample=True)
        eval_out["key"] = f"test/{self.tag}"
        batch_size = self.get_batch_size(batch)
        self.log_metrics(model, eval_out, batch_size)
        if model.global_rank == 0:
            self.save_sample(batch, eval_out, num_to_save)
            self._save_metrics_summary(eval_out)
        self._logged_samples += num_to_save

    def on_epoch_end(self, model: AutoencoderModelWrapper) -> None:
        self._logged_samples = 0

    def apply_batch_shim(self, batch) -> BatchedPerTokenExample:
        batch = self.dataset.apply_batch_shim(batch)
        return BatchedPerTokenExample(
            name=batch["scene_name"],
            index=batch["index"],
            frame_rate=batch["frame_rate"],
            video=batch[self.modality],
        )
