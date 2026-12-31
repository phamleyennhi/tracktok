from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from einops import rearrange
from jaxtyping import Float, Integer, Int64, Bool

from src.env import DEBUG
from src.misc.nn_module_tools import freeze, requires_grad
from src.misc.tensor import batched_seeded_randn, unsqueeze_as
from src.type_extensions import (
    BatchedExample,
    ConditioningCfg,
    Modality,
    Parameterization,
    TorchCfg,
)
from torch import nn, Tensor
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from .autoencoder_model_wrapper import (
    AutoencoderModelWrapper,
    AutoencoderModelWrapperCfg,
    EncoderOutput
)
from .denoiser import Denoiser, DenoiserCfg, get_denoiser, get_denoiser_class
from .flow import Flow, FlowCfg, get_flow
from .loss.denoising import DenoisingLoss, DenoisingLossCfg, get_denoising_loss
from .model_wrapper import ModelWrapper, ModelWrapperCfg
from .time_sampler import TimeSampler, TimeSamplerCfg

@dataclass
class CompileCfg:
    """Configuration for torch.compile optimization."""

    enabled: bool = True
    mode: Literal[
        "default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"
    ] = "default"
    dynamic: bool = False
    fullgraph: bool = True
    backend: str | None = None


@dataclass
class TrainCfg:
    conditioning_drop_prob: float = 0.1
    log_losses_per_time_split: bool = True
    num_time_logging_splits: int = 10
    ema_decay_rate: float = 0.9999
    gradient_checkpointing: bool = False
    compile: CompileCfg = field(default_factory=CompileCfg)


@dataclass
class PretrainedAutoencoderCfg:
    model: AutoencoderModelWrapperCfg
    checkpoint_path: Path | None = None


@dataclass(kw_only=True)
class DenoiserModelWrapperCfg(ModelWrapperCfg):
    conditioning: ConditioningCfg = field(default_factory=ConditioningCfg)
    autoencoder: PretrainedAutoencoderCfg
    loss: dict[str, DenoisingLossCfg]
    train: TrainCfg = field(default_factory=TrainCfg)
    denoiser: DenoiserCfg
    flow: FlowCfg
    time_sampler: TimeSamplerCfg
    denoiser_parameterization: Parameterization = "ut" # predict velocity instead of x0
    parameterization: Parameterization = "ut"
    ema: bool = False
    num_tokens: int = 1024
    num_classes: int | None = None
    kmeans_deterministic: bool = False
    deterministic_encoding: bool = False
    # Frame prediction: condition the denoiser on the first `num_cond_frames`
    # frames (encoded, LARP-style, into clean prefix tokens) instead of a class
    # label. See DiTFramePredictionDenoiser for the in-context conditioning.
    frame_prediction: bool = False
    num_cond_frames: int = 5
    cond_deterministic: bool = True  # encode the conditioning clip deterministically


class DenoiserModelWrapper(ModelWrapper[DenoiserModelWrapperCfg]):
    autoencoder: AutoencoderModelWrapper
    denoiser: Denoiser
    flow: Flow
    losses: dict[str, DenoisingLoss]
    time_sampler: TimeSampler

    def __init__(
        self,
        cfg: DenoiserModelWrapperCfg,
        modality_channels: dict[Modality, int],
        torch_cfg: TorchCfg,
    ) -> None:
        super().__init__(cfg, modality_channels, torch_cfg)
        if len(self.modalities) != 1:
            raise ValueError("Only one modality is supported.")
        self.modality = self.modalities[0]
        self.flow = get_flow(self.cfg.flow, self.cfg.parameterization)
        self.strict_loading = False # allow loading checkpoints with missing keys (e.g. when loading AE checkpoint without denoiser)

    def setup_training(self) -> None:
        self.time_sampler = TimeSampler(self.cfg.time_sampler)
        if self.cfg.loss is None:
            raise ValueError("Loss must be specified for training.")
        self.losses = {
            k: get_denoising_loss(v, self.flow) for k, v in self.cfg.loss.items()
        }

    def setup(self, stage: str) -> None:
        if stage == "fit":
            self.setup_training()
        return super().setup(stage)

    def configure_model(self) -> None:
        """
        Create model components in this hook for proper FSDP initialization.
        PyTorch Lightning recommends creating submodules here for FSDP compatibility.
        """

        if self.cfg.autoencoder.checkpoint_path is None:
            autoencoder = AutoencoderModelWrapper(
                self.cfg.autoencoder.model,
                self.modality_channels,
                self.torch_cfg,
            )
        else:
            autoencoder = AutoencoderModelWrapper.load_from_checkpoint(
                self.cfg.autoencoder.checkpoint_path,
                cfg=self.cfg.autoencoder.model,
                modality_channels=self.modality_channels,
                torch_cfg=self.torch_cfg,
                map_location=self.device,
                strict=False
            )

        freeze(autoencoder)
        self.autoencoder = autoencoder
        self.d_data = self.autoencoder.d_latent

        # Setup model dimensions
        self.d_out = self.d_data
        if self.cfg.flow.variance == "learned_range": # double output dimension
            self.d_out += self.d_data

        # Create denoiser
        self.denoiser = get_denoiser(
            self.cfg.denoiser,
            self.d_data,
            self.d_out,
            self.cfg.num_tokens,
            self.cfg.num_classes
        )
        if self.cfg.train.gradient_checkpointing:
            raise NotImplementedError("Gradient checkpointing not implemented yet.")

        # Create EMA denoiser if enabled
        if self.cfg.ema:
            self.ema_denoiser = AveragedModel(
                self.denoiser,
                multi_avg_fn=get_ema_multi_avg_fn(self.cfg.train.ema_decay_rate),
            )
            requires_grad(self.ema_denoiser, False)
        else:
            self.ema_denoiser = None

        # Apply FSDP scalar parameter fix to all model components
        # This uses the clean helper method from parent class
        # Only applies if using a sharded strategy (FSDP/DeepSpeed)
        self.apply_fsdp_scalar_parameter_fix()

        # Tell DDP to skip all-reduce on frozen parameters (autoencoder + EMA).
        # This avoids synchronising ~501M+ frozen params every step.
        frozen_names = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                frozen_names.append(name)
        for name, buf in self.named_buffers():
            frozen_names.append(name)
        self._ddp_params_and_buffers_to_ignore = frozen_names

    def on_fit_start(self) -> None:
        # Apply torch.compile if enabled and not in debug mode
        if self.cfg.train.compile.enabled and not DEBUG:
            compile_kwargs = {
                "mode": self.cfg.train.compile.mode,
                "dynamic": self.cfg.train.compile.dynamic,
                "fullgraph": self.cfg.train.compile.fullgraph,
            }
            if self.cfg.train.compile.backend is not None:
                compile_kwargs["backend"] = self.cfg.train.compile.backend

            # NOTE ths currently expects equal train and val batch sizes
            self.forward = torch.compile(self.forward, **compile_kwargs)

    def state_dict(self):
        # Don't save the autoencoder and text_embedder
        return {
            k: v
            for k, v in super().state_dict().items()
            if not k.startswith(("autoencoder", "text_embedder"))
        }

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Backwards compatibility for older denoiser checkpoints.

        Older DiT checkpoints stored the output head under
        ``denoiser.model.output_proj.*``. The current model uses
        ``denoiser.model.final_layer.linear.*``. Remap those keys so old
        checkpoints keep the learned output projection instead of leaving the
        new head at initialization.
        """
        state_dict = checkpoint.get("state_dict", {})

        output_proj_weight = state_dict.pop("denoiser.model.output_proj.weight", None)
        output_proj_bias = state_dict.pop("denoiser.model.output_proj.bias", None)

        if output_proj_weight is not None:
            state_dict.setdefault(
                "denoiser.model.final_layer.linear.weight", output_proj_weight
            )
        if output_proj_bias is not None:
            state_dict.setdefault(
                "denoiser.model.final_layer.linear.bias", output_proj_bias
            )

        checkpoint["state_dict"] = state_dict

    def forward(
        self,
        z_t: Float[Tensor, "batch num_tokens d_data"],
        t: Float[Tensor, "batch"],
        frame_rate: Float[Tensor, "batch"],
        label: Int64[Tensor, "batch"] | None = None,
        label_drop_mask: Bool[Tensor, "batch"] | None = None,
        sample: bool = False,
        use_ema: bool = True,  # NOTE ignored if sample == False or model has no EMA
        cond: Float[Tensor, "batch num_cond_tokens d_data"] | None = None,
    ) -> tuple[
        Float[Tensor, "batch num_tokens d_data"],
        Float[Tensor, "batch num_tokens d_data"] | None,
    ]:
        t = self.flow.adjust_time(t)
        if sample and self.ema_denoiser is not None and use_ema:
            # NOTE Do not use compile for sampling because of varying batch sizes
            denoiser = self.ema_denoiser
        else:
            denoiser = self.denoiser

        if self.cfg.frame_prediction:
            # The generic sampler passes the conditioning tokens as the 2nd
            # positional condition (-> `label`) and the cond-drop mask as
            # `label_drop_mask`; reinterpret them as the frame-prediction cond.
            if cond is None:
                cond = label
            pred = denoiser(
                z_t, t, frame_rate,
                cond=cond, cond_drop_mask=label_drop_mask, sample=sample,
            )
        else:
            pred = denoiser(
                z_t, t, frame_rate,
                label=label, label_drop_mask=label_drop_mask, sample=sample,
            )  # [B, num_tokens, d_data]

        return self._postprocess_pred(pred, z_t, t)

    def _postprocess_pred(
        self,
        pred: Float[Tensor, "batch num_tokens d_out"],
        z_t: Float[Tensor, "batch num_tokens d_data"],
        t: Float[Tensor, "batch"],  # already adjusted via flow.adjust_time
    ) -> tuple[
        Float[Tensor, "batch num_tokens d_data"],
        Float[Tensor, "batch num_tokens d_data"] | None,
    ]:
        mean_theta = pred.narrow(-1, 0, self.d_data)
        # Convert prediction from denoiser parameterization to model parameterization
        mean_theta = getattr(self.flow, f"get_{self.cfg.parameterization}")(
            unsqueeze_as(t, z_t),
            zt=z_t,
            **{self.cfg.denoiser_parameterization: mean_theta},
        )

        if self.cfg.flow.variance == "learned_range":
            v_theta = (pred.narrow(-1, self.d_data, self.d_data) + 1) / 2
        else:
            v_theta = None

        return mean_theta, v_theta

    def sample_latent(
        self,
        values: Float[Tensor, "*batch num_tokens d_latent"],
        deterministic: bool = False,
    ) -> Float[Tensor, "*batch num_tokens d_latent"]:
        autoencoder = self.autoencoder
        encoding = autoencoder.tensor_to_encoding(values) # convert latent to diagonal gaussian
        latent = autoencoder.sample_latent(encoding, deterministic=deterministic)
        return latent

    def encode(
        self,
        video_input: Float[Tensor, "batch frame channel height width"], # TCHW
        seed: Integer[Tensor, "batch"] | None = None,
        deterministic: bool = False,
        t_start: float | int = 1.0,
    ) -> tuple[
        Float[Tensor, "batch num_tokens d_latent"],
        Float[Tensor, "batch"],
    ]:
        batch_size = video_input.shape[0]
        device, dtype = video_input.device, video_input.dtype

        noise = batched_seeded_randn(
            (batch_size, self.cfg.num_tokens, self.d_data),
            dtype=dtype,
            device=device,
            seed=seed,
        )
        t = torch.full(
            (batch_size,),
            t_start,
            dtype=dtype,
            device=device,
        ) # noise level

        video = rearrange(video_input, "b f c h w -> b c f h w") # TCHW to CTHW
        if t_start < 1:
            x = self.autoencoder.encode(
                video,
                deterministic=deterministic,
                kmeans_deterministic=self.cfg.kmeans_deterministic,
            )
            x = x.latent
            latent = self.flow.marginal_q(
                x, unsqueeze_as(t, x)
            ).sample(noise) # diffuse x to time t
        else:
            latent = noise

        return latent, t


    def decode(
        self,
        latent: Float[Tensor, "batch num_tokens d_latent"],
    ) -> Float[Tensor, "batch channel frame height width"]:
        """Decodes multi-modal latent videos to the original video space."""
        latent = EncoderOutput(latent=latent) # decoder in AE expects EncoderOutput
        out = self.autoencoder.decode(latent)
        return out

    @staticmethod
    def _repeat_last_frame(
        video: Float[Tensor, "batch frame channel height width"],  # TCHW
        num_frames: int,
    ) -> Float[Tensor, "batch frame channel height width"]:
        """Repeat the last frame to reach `num_frames` (LARP `repeat_to_m_frames`)."""
        f = video.shape[1]
        if f >= num_frames:
            return video[:, :num_frames]
        pad = video[:, -1:].repeat(1, num_frames - f, 1, 1, 1)
        return torch.cat([video, pad], dim=1)

    @torch.no_grad()
    def encode_condition(
        self,
        video: Float[Tensor, "batch frame channel height width"],  # TCHW, full clip
    ) -> Float[Tensor, "batch num_cond_tokens d_latent"]:
        """Encode the frame-prediction condition: the first `num_cond_frames`
        frames with the last one repeated up to the full clip length, then encoded
        by the (frozen) autoencoder into clean prefix tokens (LARP-style)."""
        num_frames = video.shape[1]
        cond_clip = self._repeat_last_frame(
            video[:, : self.cfg.num_cond_frames], num_frames
        )
        cond_clip = rearrange(cond_clip, "b f c h w -> b c f h w")  # TCHW to CTHW
        encoder_output = self.autoencoder.encode(
            cond_clip,
            deterministic=self.cfg.cond_deterministic,
            kmeans_deterministic=self.cfg.kmeans_deterministic,
        )
        return encoder_output.latent

    def compute_losses(
        self,
        loss_fn: DenoisingLoss,
        t: Float[Tensor, "batch"],
        eps: Float[Tensor, "batch *_"],
        x: Float[Tensor, "batch *_"],
        z_t: Float[Tensor, "batch *_"],
        target: Float[Tensor, "batch *_"],
        mean_theta: Float[Tensor, "batch *_"],
        v_theta: Float[Tensor, "batch *_"] | None,
        weights: Float[Tensor, "batch"],
        step: int,
    ) -> tuple[
        Float[Tensor, ""],
        dict[str, Tensor],
    ]:
        """Compute loss and return scaling factors."""

        t_b = unsqueeze_as(t, mean_theta) # [B, 1, 1] broadcastable to [B, num_tokens, d_data]
        unweighted = loss_fn(
            t_b,
            eps,
            x,
            z_t,
            target,
            mean_theta,
            v_theta,
            global_step=step,
        )
        logs: dict[str, Tensor] = {}
        weighted = unsqueeze_as(weights, unweighted) * unweighted # for different timestep t, apply different weights
        loss = weighted.mean()
        logs["loss"] = loss.detach()

        return loss, logs

    def get_loss(
        self, batch: BatchedExample, step: int
    ) -> tuple[
        dict[str, Float[Tensor, ""]], # loss scalar per loss name
        dict[str, float | Float[Tensor, ""]] # log scalars per loss name
    ]:
        video = batch[self.modality]
        label = batch["label"]

        batch_size = video.shape[0]
        device = video.device

        # sample time
        t, weights = self.time_sampler(
            batch_size,
            num_variables=1,
            device=device,
        )
        t = t.squeeze(-1)
        weights = weights.squeeze(-1)

        # Frame prediction: encode the conditioning clip (before `video` is
        # rearranged) into clean prefix tokens; class labels are not used.
        cond = None
        if self.cfg.frame_prediction:
            cond = self.encode_condition(video)
            label = None

        # encode and sample latents
        video = rearrange(video, "b f c h w -> b c f h w")  # TCHW to CTHW
        with torch.no_grad():
            encoder_output = self.autoencoder.encode(
                video,
                deterministic=self.cfg.deterministic_encoding,
                kmeans_deterministic=self.cfg.kmeans_deterministic,
            )
        x = encoder_output.latent  # [B, num_tokens, d_latent], sampled

        # Sample z_t
        t = self.flow.adjust_time(t) # [B]
        eps = self.flow.sample_eps(x) # [B, num_tokens, d_latent]
        z_t = self.flow.get_zt(unsqueeze_as(t, x), eps=eps, x=x)

        # CFG dropout: for frame prediction this drops the conditioning tokens
        # (-> learned null), otherwise it drops the class label.
        drop_mask = None
        has_conditioning = self.cfg.frame_prediction or label is not None
        if self.cfg.train.conditioning_drop_prob > 0 and has_conditioning:
            drop_mask = torch.rand(
                batch_size, device=device
            ) < self.cfg.train.conditioning_drop_prob

        mean_theta, v_theta = self(
            z_t,
            t,
            batch["frame_rate"],
            label=label,
            label_drop_mask=drop_mask,
            cond=cond,
        ) # [B, num_tokens, d_latent]

        if self.cfg.parameterization == "eps":
            target = eps
        elif self.cfg.parameterization == "ut":
            target = self.flow.get_ut(unsqueeze_as(t, x), eps=eps, x=x)
        else:
            raise ValueError(f"Unknown parameterization {self.cfg.parameterization}")

        losses = {}
        log_losses = {}
        for k, loss_fn in self.losses.items():
            # Compute per-modality losses
            loss, logs = self.compute_losses(
                loss_fn, t, eps, x, z_t, target, mean_theta, v_theta, weights, step
            )
            losses[k] = loss
            log_losses[k] = logs["loss"]

        return losses, log_losses

    def training_step(
        self, batch: BatchedExample, batch_idx: int, dataloader_idx: int = 0
    ) -> Float[Tensor, ""]:
        # Tell the data loader processes about the current step.
        self.step_tracker.set_step(self.global_step)
        step = self.step_tracker.get_step()
        self.log("step_tracker/step", step, sync_dist=False)

        losses, log_losses = self.get_loss(batch, step)

        # Don't sync training losses across GPUs — the blocking all-reduce
        # on every step is the primary DDP throughput bottleneck.
        total_loss = 0.0
        for k, loss in losses.items():
            self.log(f"loss/weighted/{k}", loss, sync_dist=False)
            total_loss = total_loss + loss

        for key, value in log_losses.items():
            self.log(f"loss/weighted/{key}", value, sync_dist=False)

        self.log("loss/total", total_loss, sync_dist=False)
        if (
            self.global_rank == 0
            and not DEBUG
            and step % self.trainer.log_every_n_steps == 0
            and (self.trainer.fit_loop.total_batch_idx + 1)
            % self.trainer.accumulate_grad_batches
            == 0
        ):
            print(f"RANK 0: train step = {step}; loss = {total_loss:.6f};", flush=True)
        return total_loss

    def on_train_batch_end(self, outputs, batch: Any, batch_idx: int) -> None:
        if self.ema_denoiser is not None:
            self.ema_denoiser.update_parameters(self.denoiser)
        return super(ModelWrapper, self).on_train_batch_end(outputs, batch, batch_idx)

    @staticmethod
    def get_fsdp_auto_wrap_policy(
        cfg: DenoiserModelWrapperCfg,
    ) -> set[type[nn.Module]] | Callable[[nn.Module, bool, int], bool] | None:
        denoiser_class = get_denoiser_class(cfg.denoiser)
        return denoiser_class.get_fsdp_auto_wrap_policy()
