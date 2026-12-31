import os
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import time
from typing import NotRequired, TypeVar

import torch

from jaxtyping import Float, Integer, Int64, UInt8
from numpy import ndarray
from src.misc.image_io import save_video
from src.metric import get_metric
from src.model_wrapper import DenoiserModelWrapper
from src.sampler import FixedSamplerCfg, get_sampler, Sampler, SamplerCfg
from src.type_extensions import Modality, SamplingStepOutput, Scene
from torch import Tensor
from tqdm import tqdm

from ...dataset import Dataset
from ..visualizer import get_visualizer, get_visualizer_class, VideoVisualizerCfg, VisualizerCfg
from . import register_evaluation
from .denoising_evaluation import (
    BatchedEvaluationExample,
    DenoisingEvaluation,
    DenoisingEvaluationCfg,
    EvaluationOutput,
)


class BatchedSamplingExample(BatchedEvaluationExample):
    index: Integer[Tensor, "batch"]
    video: NotRequired[Float[Tensor, "batch frame _ height width"]]
    frame_rate: Float[Tensor, "batch"]
    label: NotRequired[Int64[Tensor, "batch"]]


@dataclass(kw_only=True)
class SamplingEvaluationCfg(DenoisingEvaluationCfg):
    samplers: dict[str, SamplerCfg] = field(
        default_factory=lambda: {"fixed_50": FixedSamplerCfg(50)}
    )
    num_log_samples: int | None = 1  # if None: self.__len__
    save_samples: bool = True  # whether to save test samples
    video_format: str = "mp4"
    # Visualize intermediate steps
    visualize_zt: bool = False # intermediate z_t
    visualize_x: bool = False # intermediate x_t
    visualizers: dict[str, VisualizerCfg] = field(
        default_factory=lambda: {"video": VideoVisualizerCfg()}
    )
    # Starting time for non-conditioning views/modalities (conditioning is always t=0)
    t_start: float = 1.0


T = TypeVar("T", bound=SamplingEvaluationCfg)


class SamplingEvaluationOutput(EvaluationOutput):
    sample: SamplingStepOutput


@register_evaluation("sampling", SamplingEvaluationCfg)
class SamplingEvaluation(
    DenoisingEvaluation[T, BatchedSamplingExample, SamplingEvaluationOutput]
):
    samplers: dict[str, Sampler]

    @staticmethod
    def _to_bfchw(video: Tensor) -> Tensor:
        """Convert either B C F H W or B F C H W to B F C H W."""
        if video.ndim != 5:
            raise ValueError(f"Expected 5D video tensor, got shape {tuple(video.shape)}")

        if video.shape[2] in (1, 3):
            return video
        if video.shape[1] in (1, 3):
            return video.permute(0, 2, 1, 3, 4).contiguous()

        raise ValueError(
            "Could not infer video layout. Expected either B F C H W or B C F H W, "
            f"got shape {tuple(video.shape)}"
        )

    def __init__(
        self,
        cfg: T,
        tag: str,
        dataset: Dataset,
        modality: Modality,
        deterministic: bool = False,
    ) -> None:
        assert cfg.samplers, "At least one sampler config must be provided"
        # Extract FVD config before calling super().__init__ to avoid
        # the base class instantiating FVD inside the MetricCollection
        # (FVD is epoch-level and must be handled separately).
        self._fvd_cfg = cfg.metrics.pop("fvd", None)
        super().__init__(cfg, tag, dataset, modality, deterministic=deterministic)
        self.modality = modality # video

        # Set up FVD metric separately (epoch-level accumulation)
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

        self.samplers = {k: get_sampler(c)
                         for k, c in self.cfg.samplers.items()}
        self._progress_bar = None
        # Cached denoiser FLOPs per sampling step (per-sample, in FLOPs).
        # Populated lazily on the first evaluation batch and reused for all
        # subsequent batches so the (relatively expensive) FlopCounterMode
        # pass only runs once per sampler.
        self._flops_per_step_per_sample: dict[str, float] = {}

    @property
    def num_log_samples(self) -> int:
        return (
            self.__len__()
            if self.cfg.num_log_samples is None
            else self.cfg.num_log_samples
        )

    def _close_progress_bar(self) -> None:
        if self._progress_bar is not None:
            self._progress_bar.close()
            self._progress_bar = None

    def _update_progress_bar(
        self,
        model: DenoiserModelWrapper,
        batch_size: int,
        stage: str,
    ) -> None:
        if model.global_rank != 0:
            return
        if self._progress_bar is None:
            self._progress_bar = tqdm(
                total=len(self),
                desc=stage,
                leave=True,
                file=sys.stdout,
            )
        self._progress_bar.update(batch_size)
        if self._progress_bar.n >= self._progress_bar.total:
            self._close_progress_bar()


    def apply_batch_shim(self, batch) -> BatchedSamplingExample:
        batch = self.dataset.apply_batch_shim(batch)

        # Start with basic fields
        result = BatchedSamplingExample(
            name=batch["scene_name"],
            index=batch["index"],
            frame_rate=batch["frame_rate"],
            video=batch[self.modality]
        )
        if "label" in batch:
            result["label"] = batch["label"]
        return result

    def get_zt(
        self, model: DenoiserModelWrapper, batch: BatchedSamplingExample
    ) -> tuple[
        Float[Tensor, "batch num_tokens d_latent"],
        Float[Tensor, "batch"],
    ]:
        # Encode using all available modalities with configurable t_start
        z_t, t = model.encode(
            batch[self.modality],
            seed=batch["index"] if self.deterministic else None,
            deterministic=self.deterministic,
            t_start=self.cfg.t_start
        )
        return z_t, t

    def get_conditions(
        self, model: DenoiserModelWrapper, batch: BatchedSamplingExample
    ) -> list[Tensor]:
        """Conditions passed to the sampler after ``z_t``/``t``.

        NOTE called while ``batch[self.modality]`` is still normalized (before
        ``denormalize_modality``), so subclasses that re-encode the video (e.g.
        frame prediction) see the same space the autoencoder expects. Subclasses
        override this to provide task-specific conditioning.
        """
        conditions: list[Tensor] = [batch["frame_rate"]]
        if "label" in batch:
            conditions.append(batch["label"])
        return conditions

    @torch.no_grad()
    def get_metrics(
        self, batch: BatchedSamplingExample, sampling_step_output: SamplingStepOutput
    ) -> dict[str, Float[Tensor, ""]]:
        """Compute metrics if ground truth is available."""
        if "z_t" not in sampling_step_output:
            return {}
        # Get the generated scene from sampling output
        pred_scene = sampling_step_output["z_t"]
        pred_scene = self.dataset.denormalize_modality(pred_scene, self.modality)
        pred_scene = self._to_bfchw(pred_scene)
        target = self._to_bfchw(batch[self.modality])

        # Clamp predictions and targets to valid range for metrics
        pred_clamped = pred_scene.clamp(0.0, 1.0)
        target = target.clamp(0.0, 1.0)

        # Accumulate FVD features (epoch-level metric)
        if self._fvd_metric is not None:
            if self._fvd_metric.device != pred_clamped.device:
                self._fvd_metric = self._fvd_metric.to(pred_clamped.device)
            self._fvd_metric.update(pred=pred_clamped, target=target)
            self._fvd_has_updates = True

        # Compute batch-level metrics
        metrics = {}
        metric = self.metrics(
            pred=pred_clamped,
            target=target,
        )
        for metric_name, metric_value in metric.items():
            metrics[f"{self.modality}/{metric_name}"] = metric_value

        return metrics

    @torch.no_grad()
    def _measure_flops_per_step(
        self,
        model: DenoiserModelWrapper,
        sampler: Sampler,
        z_t: Tensor,
        t: Tensor,
        conditions: list[Tensor],
    ) -> float | None:
        """Measure denoiser FLOPs for a single sampling step (per sample).

        Returns FLOPs per sample for one call to ``sampler.sampling_step``;
        callers multiply by ``num_steps`` to obtain TFLOPs per generation.
        Returns ``None`` if FLOP counting is unavailable on this platform.
        """
        try:
            from torch.utils.flop_counter import FlopCounterMode
        except ImportError:
            return None

        batch_size = z_t.size(0)
        try:
            with FlopCounterMode(display=False) as fcm:
                sampler.sampling_step(
                    model,
                    z_t.clone(),
                    t.clone(),
                    t.clone(),
                    *(c.clone() for c in conditions),
                    return_x=False,
                )
            total_flops = fcm.get_total_flops()
        except Exception:
            return None
        return total_flops / batch_size

    @torch.no_grad()
    def evaluate(
        self,
        model: DenoiserModelWrapper,
        batch: BatchedSamplingExample,
        batch_idx: int,
        return_sample: bool = True,
    ) -> Iterator[SamplingEvaluationOutput]:
        return_intermediate = return_sample and (
            self.cfg.visualize_zt or self.cfg.visualize_x
        )
        if return_intermediate:
            raise NotImplementedError(
                "return_intermediate not supported currently")

        z_t, t = self.get_zt(model, batch)
        # Build conditions from the still-normalized video (frame prediction
        # re-encodes its conditioning clip here), then denormalize for metrics.
        conditions = self.get_conditions(model, batch)
        batch[self.modality] = self.dataset.denormalize_modality(
            batch[self.modality], self.modality
        )

        for key, sampler in self.samplers.items():
            sampling_step_output = None

            device = z_t.device
            is_cuda = device.type == "cuda"

            # Lazily measure denoiser FLOPs per sampling step on the first
            # batch; cache the per-sample value so subsequent batches reuse it
            # without paying the FlopCounterMode overhead.
            if key not in self._flops_per_step_per_sample:
                self._flops_per_step_per_sample[key] = self._measure_flops_per_step(
                    model, sampler, z_t, t, conditions
                )

            # Reset peak memory stats and synchronize so the timing window
            # captures only this sampler's GPU work.
            if is_cuda:
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            start_time = time()
            for sampling_step_output in sampler.__call__(
                model,
                z_t,
                t,
                *conditions,
                return_intermediate=return_intermediate,
                return_x=self.cfg.visualize_x,
                return_zt=self.cfg.visualize_zt,
            ):
                if return_intermediate and not sampling_step_output["is_last_step"]:
                    yield SamplingEvaluationOutput(
                        key=key, names=batch["name"], sample=sampling_step_output
                    )
            if is_cuda:
                torch.cuda.synchronize(device)
            end_time = time()
            total_time = end_time - start_time
            batch_size = len(batch["name"])
            latency = total_time / batch_size
            throughput = 1 / latency
            num_steps = (
                sampler.num_noise_level_values - 1
                if sampler.num_noise_level_values is not None
                else None
            )
            # Per-sample wall-clock for one sampling step. Matches the
            # convention used in DiT/LightningDiT-style speed tables, where
            # `tflops` is also reported per-sample-per-generation.
            time_per_step = (
                total_time / (num_steps * batch_size) if num_steps else None
            )
            peak_memory_gb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                if is_cuda
                else None
            )
            flops_per_step = self._flops_per_step_per_sample.get(key)
            tflops_per_sample = (
                flops_per_step * num_steps / 1e12
                if (flops_per_step is not None and num_steps is not None)
                else None
            )
            if sampling_step_output is None:
                raise ValueError(f"Sampler {key} did not yield any output")
            # Return last special sampling step output being the final sample
            if not sampling_step_output["is_last_step"]:
                raise ValueError(
                    f"Sampler {key} finished but did not yield last step output"
                )
            eval_step_output = SamplingEvaluationOutput(
                key=key, names=batch["name"], sample=sampling_step_output
            )
            metrics = self.get_metrics(batch, sampling_step_output)
            if batch_idx > 0:
                # Skip first batch to avoid considering torch.compile
                # Ensure tensors are on the same device as input for distributed training
                metric_device = batch["frame_rate"].device
                metrics["latency"] = torch.tensor(latency, device=metric_device)
                metrics["throughput"] = torch.tensor(throughput, device=metric_device)
                if time_per_step is not None:
                    metrics["time_per_step"] = torch.tensor(
                        time_per_step, device=metric_device
                    )
                if peak_memory_gb is not None:
                    metrics["peak_memory_gb"] = torch.tensor(
                        peak_memory_gb, device=metric_device
                    )
                if tflops_per_sample is not None:
                    metrics["tflops"] = torch.tensor(
                        tflops_per_sample, device=metric_device
                    )
            eval_step_output["metrics"] = metrics
            yield eval_step_output

    def log_scene(
        self,
        log_video: Callable[[str, list[Tensor]], None],
        key: str,
        batch: BatchedSamplingExample,
        scene: Scene,
        num_log: int | None = None,
    ) -> None:
        pred = scene
        if num_log is not None:
            pred = pred[slice(num_log)]
            if self.modality in batch and batch[self.modality].shape == pred.shape:
                gt_data = batch[self.modality][slice(num_log)]
            else:
                gt_data = None

        for vis_key, visualizer in self.visualizers.items():
            videos = visualizer.visualize(pred, gt_data)
            log_key = f"{key}/{self.modality}/{vis_key}"
            if isinstance(videos, dict):
                for video_key, video in videos.items():
                    log_video(f"{log_key}/{video_key}", list(video))
            else:
                log_video(log_key, list(videos))

    def log_sample(
        self,
        model: DenoiserModelWrapper,
        batch: BatchedSamplingExample,
        eval_out: SamplingEvaluationOutput,
        num_log: int | None = None,
        log_x: bool = False,
        log_zt: bool = False,
    ) -> None:
        step = model.step_tracker.get_step()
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
        if log_x:
            if "x" not in eval_out["sample"]:
                raise ValueError(
                    "Tried logging x but not given in eval output")
            self.log_scene(
                log_video,
                f"{eval_out['key']}/x/{eval_out['sample']['step']}",
                batch,
                eval_out["sample"]["x"],
                num_log,
            )
        if log_zt:
            if "z_t" not in eval_out["sample"]:
                raise ValueError(
                    "Tried logging z_t but not given in eval output")
            self.log_scene(
                log_video,
                f"{eval_out['key']}/z_t/{eval_out['sample']['step']}",
                batch,
                eval_out["sample"]["z_t"],
                num_log,
            )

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

    def save_scene(
        self,
        output_path: Path,
        names: list[str],
        key: str,
        batch: BatchedSamplingExample,
        scene: Scene,
        num_save: int | None = None,
    ) -> None:
        fps = batch["frame_rate"].tolist()
        pred = scene
        if num_save is not None:
            names = names[slice(num_save)]
            fps = fps[slice(num_save)]
            pred = pred[slice(num_save)]

        if self.modality in batch and batch[self.modality].shape == scene.shape:
            gt_data = batch[self.modality]
            if num_save is not None:
                gt_data = gt_data[slice(num_save)]
        else:
            gt_data = None
        for vis_key, visualizer in self.visualizers.items():
            videos = visualizer.visualize(pred, gt_data)
            save_key = f"{key}/{self.modality}/{vis_key}"
            if isinstance(videos, dict):
                for video_key, video in videos.items():
                    self.save_videos(
                        os.path.join(save_key, video_key),
                        names,
                        video,
                        output_path,
                        fps,
                    )
            else:
                self.save_videos(
                    save_key, names, videos, output_path, fps)

    def save_sample(
        self,
        batch: BatchedSamplingExample,
        eval_out: SamplingEvaluationOutput,
        num_save: int | None = None,
        save_x: bool = False,
        save_zt: bool = False,
    ) -> None:
        output_path = self.output_path / Path(eval_out["key"])

        if save_x:
            if "x" not in eval_out["sample"]:
                raise ValueError(
                    "Try to visualize x but not given in eval output")
            self.save_scene(
                output_path,
                eval_out["names"],
                f"{eval_out['key']}/x/{eval_out['sample']['step']}",
                batch,
                eval_out["sample"]["x"],
                num_save=num_save,
            )
        if save_zt:
            if "z_t" not in eval_out["sample"]:
                raise ValueError(
                    "Try to visualize z_t but not given in eval output")
            self.save_scene(
                output_path,
                eval_out["names"],
                f"{eval_out['key']}/z_t/{eval_out['sample']['step']}",
                batch,
                eval_out["sample"]["z_t"],
                num_save=num_save,
            )

    def denormalize_scene(
        self,
        scene: Scene,
    ) -> Scene:
        scene = self.dataset.denormalize_modality(
            scene, self.modality
        )
        return scene

    def denormalize_sample(self, sample: SamplingStepOutput) -> SamplingStepOutput:
        if "x" in sample:
            sample["x"] = self.denormalize_scene(sample["x"])
        if "z_t" in sample:
            sample["z_t"] = self.denormalize_scene(sample["z_t"])
        return sample

    def _reset_fvd_tracking(self) -> None:
        """Reset FVD metric state for a new evaluation epoch."""
        if self._fvd_metric is None:
            return
        self._fvd_metric.reset()
        self._fvd_log_key = None
        self._fvd_has_updates = False

    def on_epoch_end(self, model: DenoiserModelWrapper) -> None:
        """Compute and log epoch-level FVD after all batches are processed."""
        if self._fvd_metric is None or not self._fvd_has_updates:
            self._close_progress_bar()
            return
        if self._fvd_log_key is None:
            self._close_progress_bar()
            return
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
        self._close_progress_bar()

    def validate(
        self, model: DenoiserModelWrapper, batch: BatchedSamplingExample, batch_idx: int
    ) -> None:
        if self._fvd_metric is not None and batch_idx == 0:
            self._reset_fvd_tracking()
        if batch_idx == 0:
            self._close_progress_bar()
        batch_size = len(batch["name"])
        num_log_samples = max(
            0, min(batch_size, self.num_log_samples - batch_size * batch_idx)
        )
        # NOTE logging only in rank zero process
        log_samples = model.global_rank == 0 and num_log_samples > 0
        res: SamplingEvaluationOutput
        for res in self.evaluate(model, batch, batch_idx, return_sample=log_samples):
            res["key"] = f"val/{self.tag}/{res['key']}"
            # TODO find cleaner way for denormalization
            if log_samples or res["sample"]["is_last_step"]:
                res["sample"] = self.denormalize_sample(res["sample"])
            if log_samples:
                self.log_sample(
                    model,
                    batch,
                    res,
                    num_log_samples,
                    log_x=self.cfg.visualize_x,
                    log_zt=self.cfg.visualize_zt or res["sample"]["is_last_step"],
                )
            if res["sample"]["is_last_step"]:
                if self._fvd_metric is not None:
                    self._fvd_log_key = res["key"]
                self.log_metrics(model, res, batch_size)
        self._update_progress_bar(model, batch_size, "Validating")

    def test(
        self, model: DenoiserModelWrapper, batch: BatchedSamplingExample, batch_idx: int
    ) -> None:
        if self._fvd_metric is not None and batch_idx == 0:
            self._reset_fvd_tracking()
        if batch_idx == 0:
            self._close_progress_bar()
        batch_size = len(batch["name"])
        num_save_samples = max(
            0, min(batch_size, self.num_log_samples - batch_size * batch_idx)
        )
        save_samples = model.global_rank == 0 and self.cfg.save_samples and num_save_samples > 0
        res: SamplingEvaluationOutput
        for res in self.evaluate(
            model, batch, batch_idx, return_sample=save_samples
        ):
            res["key"] = f"test/{self.tag}/{res['key']}"
            # TODO find cleaner way for denormalization
            if save_samples or res["sample"]["is_last_step"]:
                res["sample"] = self.denormalize_sample(res["sample"])
            if save_samples:
                self.save_sample(
                    batch,
                    res,
                    num_save=num_save_samples,
                    save_x=self.cfg.visualize_x,
                    save_zt=self.cfg.visualize_zt or res["sample"]["is_last_step"],
                )
            if res["sample"]["is_last_step"]:
                if self._fvd_metric is not None:
                    self._fvd_log_key = res["key"]
                self.log_metrics(model, res, batch_size)
        self._update_progress_bar(model, batch_size, "Testing")

    def __getitem__(self, index: int):
        # Load all views and modalities if present
        sample = super().__getitem__(index)
        sample["name"] = (
            str(index)
            if "path" not in sample
            else os.path.join(sample["path"], str(index))
        )
        return sample
