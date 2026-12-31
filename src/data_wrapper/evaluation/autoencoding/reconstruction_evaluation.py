import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import time
from typing import NotRequired

import torch
from einops import rearrange
from jaxtyping import Float, Integer, UInt8
from numpy import ndarray
from torch import nn
from src.misc.image_io import prep_videos, save_video
from src.model_wrapper import AutoencoderModelWrapper
from src.model_wrapper.autoencoder.autoencoder import EncoderOutput
from src.metric import get_metric
from src.type_extensions import Modality
from torch import Tensor

from ...dataset import Dataset

from ..visualizer import get_visualizer, get_visualizer_class, Visualizer, VisualizerCfg
from . import register_autoencoding_evaluation
from .autoencoding_evaluation import (
    AutoencodingEvaluation,
    AutoencodingEvaluationCfg,
    BatchedEvaluationExample,
    EvaluationOutput,
)


class BatchedReconstructionExample(BatchedEvaluationExample):
    index: Integer[Tensor, "batch"]
    frame_rate: Float[Tensor, "batch"]
    video: Float[Tensor, "batch frame channel height width"]


@dataclass(kw_only=True)
class ReconstructionEvaluationCfg(AutoencodingEvaluationCfg):
    num_log_samples: int | None = 1  # if None: self.__len__
    save_samples: bool = True  # whether to save samples
    video_format: str = "mp4"
    kmeans_deterministic: bool = True
    # Reconstruct each clip as consecutive `chunk_frames`-frame chunks and stitch
    # the results back together. Needed when the clip is longer than the
    # autoencoder's context: FVD's I3D rejects clips under 9 frames, so a 4-frame
    # tokenizer can only be scored by chunking a 16-frame clip. The stitched clip
    # has no cross-chunk temporal continuity, which FVD will measure.
    # None reconstructs the whole clip in one pass.
    chunk_frames: int | None = None
    visualizers: dict[str, VisualizerCfg] | None = None
    # Token-map visualisation: render a per-pixel attribution map by ablating
    # each bottleneck token (zero-out) and assigning every pixel to the
    # token whose removal changes the reconstruction the most. The assigned
    # token's PCA-projected bottleneck representation provides the colour.
    log_token_pca: bool = False
    # Number of bottleneck tokens decoded per ablation pass (memory knob).
    token_pca_chunk_size: int = 32
    # Blend weight when overlaying the PCA token map on the reconstruction.
    # 0.0 = reconstruction only, 1.0 = PCA only.
    token_pca_overlay_alpha: float = 0.5


class ReconstructionEvaluationOutput(EvaluationOutput):
    sample: NotRequired[Float[Tensor, "batch frame channels height width"]]
    token_pca: NotRequired[Float[Tensor, "batch frame 3 height width"]]


@register_autoencoding_evaluation("reconstruction", ReconstructionEvaluationCfg)
class ReconstructionEvaluation(
    AutoencodingEvaluation[
        ReconstructionEvaluationCfg,
        BatchedReconstructionExample,
        ReconstructionEvaluationOutput,
    ]
):
    visualizers: dict[str, Visualizer]

    def __init__(
        self,
        cfg: ReconstructionEvaluationCfg,
        tag: str,
        dataset: Dataset,
        modality: Modality,
        deterministic: bool = False,
    ) -> None:
        # Extract the FVD config before calling super().__init__ to
        # avoid the base class instantiating it inside the MetricCollection
        # (which would wastefully load heavy feature extractors a second time).
        if cfg.chunk_frames is not None and cfg.log_token_pca:
            # The token map encodes the whole clip in one pass, which is exactly
            # what chunk_frames exists to avoid.
            raise ValueError("log_token_pca is not supported with chunk_frames")
        # Preserve the historical training key while identifying validation rFVD correctly.
        if cfg.dataset_split == "val" and tag.endswith("/reconstruction_train_fvd"):
            tag = tag.removesuffix("_train_fvd") + "_val_fvd"
        self._fvd_cfg = cfg.metrics.pop("fvd", None)
        super().__init__(cfg, tag, dataset, modality, deterministic)
        self._fvd_metric = None
        self._fvd_log_key: str | None = None
        self._fvd_has_updates = False
        if self._fvd_cfg is not None:
            self._fvd_metric = get_metric(self._fvd_cfg)
            # Restore the original cfg so it remains introspectable
            cfg.metrics["fvd"] = self._fvd_cfg
        self.visualizers = {}
        if self.cfg.visualizers is not None:
            for k, vis_cfg in self.cfg.visualizers.items():
                visualizer = get_visualizer(vis_cfg)
                if not visualizer.modality == modality:
                    raise ValueError(
                        f"Visualizer {get_visualizer_class(vis_cfg)} does not support evaluation {modality} modality"
                    )
                self.visualizers[k] = visualizer

    @property
    def num_log_samples(self) -> int:
        return (
            self.__len__()
            if self.cfg.num_log_samples is None
            else self.cfg.num_log_samples
        )

    @staticmethod
    def get_batch_size(batch: BatchedReconstructionExample) -> int:
        return batch["index"].size(0)

    @torch.no_grad()
    def get_metric_scores(
        self,
        pred: Float[Tensor, "batch frame channel height width"],
        target: Float[Tensor, "batch frame channel height width"],
    ) -> dict[str, Float[Tensor, ""]]:
        pred = pred.clamp(0.0, 1.0)
        target = target.clamp(0.0, 1.0)
        if self._fvd_metric is not None:
            if self._fvd_metric.device != pred.device:
                self._fvd_metric = self._fvd_metric.to(pred.device)
            self._fvd_metric.update(pred=pred, target=target)
            self._fvd_has_updates = True
        return self.metrics(pred=pred, target=target)

    def _reset_fvd_tracking(self) -> None:
        if self._fvd_metric is None:
            return
        self._fvd_metric.reset()
        self._fvd_log_key = None
        self._fvd_has_updates = False

    def on_epoch_end(self, model: AutoencoderModelWrapper) -> None:
        if self._fvd_metric is not None and self._fvd_has_updates and self._fvd_log_key is not None:
            fvd_val = self._fvd_metric.compute()
            model.log(
                f"{self._fvd_log_key}/fvd",
                fvd_val,
                add_dataloader_idx=False,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
            if model.global_rank == 0:
                print(f"FVD computed over {len(self)} samples")
            self._fvd_has_updates = False

    def _token_pca_panel(
        self,
        original: Float[Tensor, "batch frame 3 height width"],
        reconstruction: Float[Tensor, "batch frame 3 height width"],
        token_pca: Float[Tensor, "batch frame 3 height width"],
    ) -> Float[Tensor, "batch frame 3 height panel_width"]:
        """Build [original | alpha*token_pca + (1-alpha)*reconstruction]."""
        alpha = self.cfg.token_pca_overlay_alpha
        overlay = (
            alpha * token_pca.to(reconstruction)
            + (1.0 - alpha) * reconstruction
        ).clamp(0.0, 1.0)
        original = original.to(overlay)
        # Concatenate along width.
        return torch.cat([original, overlay], dim=-1)

    @staticmethod
    def _pca_rgb(
        tokens: Float[Tensor, "batch num_tokens dim"],
    ) -> Float[Tensor, "batch num_tokens 3"]:
        """Per-batch PCA of (B, K, D) tokens to RGB in [0, 1]."""
        B, K, _ = tokens.shape
        x = tokens.float()
        centered = x - x.mean(dim=1, keepdim=True)
        out = torch.empty(B, K, 3, device=x.device, dtype=x.dtype)
        for i in range(B):
            # SVD is more numerically stable than direct eigendecomposition.
            _, _, Vh = torch.linalg.svd(centered[i], full_matrices=False)
            n_comp = min(3, Vh.shape[0])
            proj = centered[i] @ Vh[:n_comp].T
            if n_comp < 3:
                proj = nn.functional.pad(proj, (0, 3 - n_comp))
            mins = proj.min(dim=0).values
            span = (proj.max(dim=0).values - mins).clamp(min=1e-8)
            out[i] = ((proj - mins) / span).clamp(0.0, 1.0)
        return out

    @torch.no_grad()
    def _compute_token_pca_video(
        self,
        model: AutoencoderModelWrapper,
        video: Float[Tensor, "batch frame channel height width"],
        full_reconstruction: Float[Tensor, "batch frame channel height width"],
    ) -> Float[Tensor, "batch frame 3 height width"]:
        """Render a per-pixel token-attribution map at the input resolution.

        For each bottleneck token `q`, zero it out and re-decode to get an
        ablated reconstruction. The per-pixel L2 distance between the
        ablated and full reconstructions measures how much that token
        "owns" each pixel. Every pixel is then assigned to its highest-
        impact token and painted with that token's PCA-projected colour.
        """
        ae = model.autoencoder
        B, Fr, _, H, W = video.shape
        x = rearrange(video, "b f c h w -> b c f h w")
        # Match the `forward` path used to produce `full_reconstruction`:
        # encode without latent normalisation so `_decode` operates on the
        # same latents that produced `full_reconstruction`.
        enc_out = ae.encode(
            x, deterministic=True, normalize=False, kmeans_deterministic=True,
        )
        z = enc_out.latent  # (B, Q, d_latent)
        Q, d_latent = z.shape[1], z.shape[2]

        # `full_reconstruction` comes from the model wrapper as (B, F, C, H, W).
        full = rearrange(full_reconstruction, "b f c h w -> b c f h w")

        # Decode every single-token ablation in chunks and accumulate per-pixel
        # L2 (over channels) against the full reconstruction.
        impact = torch.empty(B, Q, Fr, H, W, device=z.device, dtype=z.dtype)
        chunk_size = max(1, self.cfg.token_pca_chunk_size)
        for start in range(0, Q, chunk_size):
            end = min(start + chunk_size, Q)
            m = end - start
            z_chunk = (
                z.unsqueeze(1).expand(B, m, Q, d_latent).clone()
            )
            for j in range(m):
                z_chunk[:, j, start + j, :] = 0.0
            z_chunk = rearrange(z_chunk, "b m n d -> (b m) n d")
            decoded = ae._decode(
                EncoderOutput(
                    latent=z_chunk,
                    latent_dist=None,
                    trajectory_id=None,
                    video_id=None,
                )
            )  # ((b m), C, F, H, W) — or (rgb, semantic) for the split decoder
            if isinstance(decoded, tuple):
                decoded = decoded[0]  # RGB reconstruction; drop semantic head
            decoded = rearrange(
                decoded, "(b m) c f h w -> b m c f h w", b=B, m=m,
            )
            diff = (decoded - full.unsqueeze(1)).pow(2).sum(dim=2).sqrt()
            impact[:, start:end] = diff

        # Per-pixel argmax over tokens: (B, F, H, W) in [0, Q).
        assignments = impact.argmax(dim=1)

        # PCA-colour all Q bottleneck tokens: (B, Q, 3) in [0, 1].
        token_colors = self._pca_rgb(z)

        # Gather per-pixel colours. token_colors[b, assignments[b, f, h, w]].
        batch_index = (
            torch.arange(B, device=z.device).view(B, 1).expand(B, Fr * H * W)
        )
        flat_assign = assignments.reshape(B, -1)
        flat_colors = token_colors[batch_index, flat_assign]  # (B, F*H*W, 3)
        grid = flat_colors.view(B, Fr, H, W, 3).permute(0, 1, 4, 2, 3)
        return grid.clamp(0.0, 1.0)

    @torch.no_grad()
    def _reconstruct(
        self,
        model: AutoencoderModelWrapper,
        video: Float[Tensor, "batch frame channel height width"],
    ) -> Float[Tensor, "batch frame channel height width"]:
        """Reconstruct a clip, chunking it to the autoencoder's context if configured."""
        forward = partial(
            model,
            deterministic=True,
            kmeans_deterministic=self.cfg.kmeans_deterministic,
        )
        chunk = self.cfg.chunk_frames
        if chunk is None:
            return forward(video)
        num_frames = video.size(1)
        if num_frames % chunk != 0:
            raise ValueError(
                f"chunk_frames={chunk} does not divide the {num_frames}-frame clip; "
                "set data.<split>.dataset.num_frames to a multiple of chunk_frames."
            )
        # Fold the chunks into the batch so they still run as one forward pass.
        chunks = rearrange(video, "b (n f) c h w -> (b n) f c h w", f=chunk)
        return rearrange(
            forward(chunks), "(b n) f c h w -> b (n f) c h w", b=video.size(0)
        )

    @torch.no_grad()
    def evaluate(
        self,
        model: AutoencoderModelWrapper,
        batch: BatchedReconstructionExample,
        batch_idx: int,
        return_sample: bool = True,
    ) -> ReconstructionEvaluationOutput:
        start_time = time()
        reconstruction = self._reconstruct(model, batch["video"])
        reconstruction = reconstruction.clamp(-1.0, 1.0)
        end_time = time()
        # Capture a PCA token map while inputs are still in normalized [-1, 1]
        # space (required by `_encode_with_vjepa`).
        token_pca = None
        if return_sample and self.cfg.log_token_pca:
            token_pca = self._compute_token_pca_video(
                model, batch["video"], reconstruction,
            )
        # Metric computation and visualization require denormlized values
        batch["video"] = self.dataset.denormalize_modality(
            batch["video"], self.modality
        )
        reconstruction = self.dataset.denormalize_modality(
            reconstruction, self.modality
        )

        metrics = self.get_metric_scores(batch["video"], reconstruction)
        latency = (end_time - start_time) / self.get_batch_size(batch)
        throughput = 1 / latency
        if batch_idx > 0:
            # Skip first batch to avoid considering torch.compile
            # Ensure tensors are on the same device as input for distributed training
            device = batch["video"].device
            metrics["latency"] = torch.tensor(latency, device=device)
            metrics["throughput"] = torch.tensor(throughput, device=device)
        eval_output = ReconstructionEvaluationOutput(
            key=self.tag, names=batch["name"], metrics=metrics
        )
        if return_sample:
            eval_output["sample"] = reconstruction
            if token_pca is not None:
                eval_output["token_pca"] = token_pca
        return eval_output

    def log_sample(
        self,
        model: AutoencoderModelWrapper,
        batch: BatchedReconstructionExample,
        eval_out: ReconstructionEvaluationOutput,
        num_log: int | None = None,
    ) -> None:
        assert "sample" in eval_out
        step = model.step_tracker.get_step()
        original = batch["video"][slice(num_log)]
        reconstruction = eval_out["sample"][slice(num_log)]
        names = eval_out["names"][slice(num_log)]
        frame_rates = batch["frame_rate"][slice(num_log)].tolist()
        num_samples = len(names)
        log_video = partial(
            model.logger.log_video,
            step=step,
            caption=names,
            fps=frame_rates,
            format=num_samples * [self.cfg.video_format],
        )
        for vis_key, visualizer in self.visualizers.items():
            videos = visualizer.visualize(reconstruction, original)
            if isinstance(videos, dict):
                for video_key, video in videos.items():
                    log_video(
                        f"{eval_out['key']}/{vis_key}/{video_key}", list(video))
            else:
                log_video(f"{eval_out['key']}/{vis_key}", list(videos))
        if "token_pca" in eval_out:
            token_pca = eval_out["token_pca"][slice(num_log)]
            panel = self._token_pca_panel(original, reconstruction, token_pca)
            panel_videos = prep_videos(panel, value_range=(0.0, 1.0))
            log_video(f"{eval_out['key']}/token_pca", list(panel_videos))

    def save_videos(
        self,
        key: str,
        names: list[str],
        videos: UInt8[ndarray, "batch frame channel height width"],
        output_path: Path,
        fps: list[float],
    ) -> None:
        for i, v in enumerate(videos):
            save_video(
                v,
                output_path / f"{names[i]}" / f"{key}.{self.cfg.video_format}",
                fps=fps[i],
            )

    def save_sample(
        self,
        batch: BatchedReconstructionExample,
        eval_out: ReconstructionEvaluationOutput,
    ) -> None:
        assert "sample" in eval_out
        output_path = self.output_path / Path(eval_out["key"])
        fps = batch["frame_rate"].tolist()
        for vis_key, visualizer in self.visualizers.items():
            videos = visualizer.visualize(eval_out["sample"], batch["video"])
            if isinstance(videos, dict):
                for video_key, video in videos.items():
                    self.save_videos(
                        os.path.join(vis_key, video_key),
                        eval_out["names"],
                        video,
                        output_path,
                        fps,
                    )
            else:
                self.save_videos(
                    vis_key, eval_out["names"], videos, output_path, fps)
        if "token_pca" in eval_out:
            panel = self._token_pca_panel(
                batch["video"], eval_out["sample"], eval_out["token_pca"],
            )
            panel_videos = prep_videos(panel, value_range=(0.0, 1.0))
            self.save_videos(
                "token_pca", eval_out["names"], panel_videos, output_path, fps,
            )

    def validate(
        self,
        model: AutoencoderModelWrapper,
        batch: BatchedReconstructionExample,
        batch_idx: int,
    ) -> None:
        if self._fvd_metric is not None and batch_idx == 0:
            self._reset_fvd_tracking()
        batch_size = batch["index"].size(0)
        num_log_samples = max(
            0,
            min(batch_size, self.num_log_samples - batch_size * batch_idx),
        )
        # NOTE logging only in rank zero process
        log_samples = model.global_rank == 0 and num_log_samples > 0
        eval_out = self.evaluate(
            model, batch, batch_idx, return_sample=log_samples)
        eval_out["key"] = f"test/{eval_out['key']}"
        if log_samples:
            self.log_sample(model, batch, eval_out, num_log_samples)
        if self._fvd_metric is not None:
            self._fvd_log_key = eval_out["key"]
        self.log_metrics(model, eval_out, self.get_batch_size(batch))

    def test(
        self,
        model: AutoencoderModelWrapper,
        batch: BatchedReconstructionExample,
        batch_idx: int,
    ) -> None:
        if self._fvd_metric is not None and batch_idx == 0:
            self._reset_fvd_tracking()
        eval_out = self.evaluate(
            model, batch, batch_idx, return_sample=self.cfg.save_samples
        )
        eval_out["key"] = f"test/{eval_out['key']}"
        if self.cfg.save_samples:
            self.save_sample(batch, eval_out)
        if self._fvd_metric is not None:
            self._fvd_log_key = eval_out["key"]
        self.log_metrics(model, eval_out, self.get_batch_size(batch))

    def apply_batch_shim(self, batch) -> BatchedReconstructionExample:
        batch = self.dataset.apply_batch_shim(batch)
        return BatchedReconstructionExample(
            name=batch["scene_name"],
            index=batch["index"],
            frame_rate=batch["frame_rate"],
            video=batch[self.modality],
        )
