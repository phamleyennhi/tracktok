from dataclasses import dataclass, field
from typing import Literal

import torch

from einops import rearrange
from jaxtyping import Float, Int

from src.env import DEBUG
from src.misc.tensor import unsqueeze_as
from src.type_extensions import BatchedExample, DiagonalGaussian, Modality, TorchCfg
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from .autoencoder import Autoencoder, AutoencoderCfg, EncoderOutput, get_autoencoder
from .flow import Flow, FlowCfg, get_flow
from .loss.autoencoding import (
    AutoencodingLoss,
    AutoencodingLossCfg,
    get_autoencoding_loss,
)
from .loss.autoencoding.gan import GAN, apply_spectral_norm

from .discriminator import DiscriminatorCfg, get_discriminator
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
    compile_vjepa: bool = True
    """Also compile the frozen V-JEPA2 backbone (largest FLOPs). External
    torch.hub code -> compiled with fullgraph=False to tolerate graph breaks."""
    compile_discriminator: bool = True
    """Also compile the GAN discriminator. External hub backbone -> compiled
    with fullgraph=False. No effect for configs without a discriminator."""

@dataclass
class TrainCfg:
    gradient_checkpoint_autoencoder: bool = False
    compile: CompileCfg = field(default_factory=CompileCfg)


@dataclass(kw_only=True)
class AutoencoderModelWrapperCfg(ModelWrapperCfg):
    autoencoder: AutoencoderCfg
    discriminator: DiscriminatorCfg | None = None
    loss: dict[str, AutoencodingLossCfg] | None = None
    flow: FlowCfg | None = None
    time_sampler: TimeSamplerCfg | None = None
    train: TrainCfg = field(default_factory=TrainCfg)


class AutoencoderModelWrapper(ModelWrapper[AutoencoderModelWrapperCfg]):
    losses: dict[str, AutoencodingLoss] | None = None
    autoencoder: Autoencoder
    flow: Flow | None = None
    time_sampler: TimeSampler | None = None

    def __init__(
        self,
        cfg: AutoencoderModelWrapperCfg,
        modality_channels: dict[Modality, int],
        torch_cfg: TorchCfg,
    ) -> None:
        super().__init__(cfg, modality_channels, torch_cfg)
        if len(self.modalities) != 1:
            raise ValueError("Only one modality is supported.")
        self.modality = self.modalities[0]
        d_autoencoder = modality_channels[self.modality]
        self.autoencoder = get_autoencoder(cfg.autoencoder, d_autoencoder)

        # Create losses in __init__ (before DDP wrapping) so that any
        # torch.hub.load calls (e.g. DINOv2 discriminator) happen once on the
        # main process, not per-rank inside setup() where they can hang.
        if cfg.loss is not None:
            self.losses = {k: get_autoencoding_loss(v) for k, v in cfg.loss.items()}
        else:
            self.losses = None

        # Create discriminator as a top-level registered nn.Module so DDP
        # handles gradient sync, device placement, and state_dict automatically.
        if cfg.discriminator is not None:
            self.discriminator = get_discriminator(cfg.discriminator)
            # Apply spectral norm if requested by GAN loss config
            if self.gan_loss is not None and self.gan_loss.cfg.spectral_norm:
                apply_spectral_norm(self.discriminator)
            # Register LeCam EMA buffers (persistent so they're in state_dict)
            self.register_buffer("lecam_ema_real", torch.zeros(1))
            self.register_buffer("lecam_ema_fake", torch.zeros(1))
        else:
            self.discriminator = None

        # Tell DDP to ignore frozen parameters (VJEPA encoder ~326M, DINOv2
        # backbone ~22M).  With find_unused_parameters=True, DDP traverses
        # ALL tracked params every backward pass to identify unused ones.
        # Excluding 348M frozen params reduces this from 501M→153M, cutting
        # the per-step DDP overhead dramatically.
        frozen = [n for n, p in self.named_parameters() if not p.requires_grad]
        if frozen:
            self._ddp_params_and_buffers_to_ignore = frozen

    @property
    def gan_loss(self) -> GAN | None:
        """Get GAN loss from losses dict if present."""
        if self.losses is None:
            return None
        for loss in self.losses.values():
            if isinstance(loss, GAN):
                return loss
        return None

    @property
    def automatic_optimization(self) -> bool:
        """Use manual optimization only for actual GAN training."""
        return not (self.discriminator is not None and self.gan_loss is not None)

    # TODO find better way! adapter does not need to have any downscaling
    @property
    def spatial_downscale_factor(self) -> int:
        return self.autoencoder.decoder_patch_size

    @property
    def temporal_downscale_factor(self) -> int:
        return self.autoencoder.decoder_temporal_patch_size

    @property
    def d_latent(self) -> int:
        return self.autoencoder.d_latent

    def get_num_latent_frames(self, num_input_frames: int) -> int:
        return self.autoencoder.get_num_latent_frames(num_input_frames)

    def get_latent_frame_shape(self, frame_shape: tuple[int, int]) -> tuple[int, int]:
        return self.autoencoder.get_latent_frame_shape(frame_shape)

    def tensor_to_encoding(
        self, tensor: Float[Tensor, "*batch n_tokens d_latent"]
    ) -> DiagonalGaussian:
        return self.autoencoder.tensor_to_encoding(tensor)

    def sample_latent(
        self, encoding: DiagonalGaussian, deterministic: bool = False
    ) -> Float[Tensor, "*batch n_tokens d_latent"]:
        return self.autoencoder.sample_latent(encoding, deterministic)

    def setup_training(self) -> None:
        if (self.cfg.flow is None) != (self.cfg.time_sampler is None):
            raise ValueError(
                "Either both flow and time_sampler must be None or both must be specified."
            )
        if self.cfg.flow is not None:
            self.flow = get_flow(self.cfg.flow)
        else:
            self.flow = None
        if self.cfg.time_sampler is not None:
            self.time_sampler = TimeSampler(self.cfg.time_sampler)
        if self.losses is None:
            raise ValueError("Loss must be specified for training.")

        # Validate GAN loss requires a discriminator
        if self.gan_loss is not None and self.discriminator is None:
            raise ValueError(
                "GAN loss is configured but no discriminator was provided. "
                "Add a 'discriminator' section to model_wrapper config."
            )
        if self.discriminator is not None and self.gan_loss is None:
            raise ValueError(
                "Discriminator is configured but no GAN loss was provided. "
                "Add a 'gan' loss entry or remove discriminator."
            )

        # Log if GAN training is enabled (detected via gan_loss property)
        if self.gan_loss is not None:
            print(f"GAN training enabled: using manual optimization with dual optimizers")

    def setup(self, stage: str) -> None:
        if stage == "fit":
            self.setup_training()
        return super().setup(stage)

    def on_fit_start(self) -> None:
        # Apply torch.compile if enabled and not in debug mode.
        #
        # Compile the heavy compute submodules IN PLACE (nn.Module.compile)
        # rather than wrapping get_loss:
        #  - Both training paths reach autoencoder.encoder / .decoder /
        #    .vjepa_encoder via _encode / _decode, so this covers GAN configs
        #    (which never call get_loss).
        #  - In-place compile leaves state_dict keys unchanged -> Lightning
        #    checkpoint save/resume is unaffected (torch.compile(module) would
        #    insert an `_orig_mod.` prefix and break checkpoints).
        #  - It excludes compile-hostile code: k-means, DiagonalGaussian, the
        #    loss functions, and the per-step Python `step` int all stay eager.
        cfg = self.cfg.train.compile
        if not (cfg.enabled and not DEBUG):
            return

        compile_kwargs = {
            "mode": cfg.mode,
            "dynamic": cfg.dynamic,
            "fullgraph": cfg.fullgraph,
        }
        if cfg.backend is not None:
            compile_kwargs["backend"] = cfg.backend

        # Trainable transformer stacks - pure, static-shape, compile-safe.
        self.autoencoder.encoder.compile(**compile_kwargs)
        self.autoencoder.decoder.compile(**compile_kwargs)

        # External hub backbones -> fullgraph=False so graph breaks degrade
        # gracefully instead of raising.
        hub_kwargs = {**compile_kwargs, "fullgraph": False}
        if cfg.compile_vjepa and hasattr(self.autoencoder, "vjepa_encoder"):
            self.autoencoder.vjepa_encoder.compile(**hub_kwargs)
        if cfg.compile_discriminator and self.discriminator is not None:
            self.discriminator.compile(**hub_kwargs)

    def encode(
        self,
        video: Float[Tensor, "batch channel frame height width"],
        deterministic: bool = False,
        traj_masks: Int[Tensor, "batch frame height width"] | None = None,
        kmeans_deterministic: bool = False,
        **kwargs,
    ) -> EncoderOutput:  # Token-based: (B, N_tokens, D_latent)
        return self.autoencoder.encode(
            video,
            deterministic=deterministic,
            traj_masks=traj_masks,
            kmeans_deterministic=kmeans_deterministic,
            **kwargs,
        )

    def decode(
        self,
        encoder_output: EncoderOutput,
        t: Float[Tensor, "batch"] | None = None,
    ) -> Float[Tensor, "batch channel frame height width"]:
        return self.autoencoder.decode(encoder_output, t)

    def forward(
        self,
        video: Float[Tensor, "*batch frame channel height width"],
        deterministic: bool = False,
        traj_masks: Int[Tensor, "batch frame height width"] | None = None,
        kmeans_deterministic: bool = False,
    ) -> Tensor:
        batch_shape = video.shape[:-4]
        video = rearrange(video, "... f c h w -> (...) c f h w")
        if self.autoencoder is not None:
            out: Tensor = self.autoencoder(
                video,
                deterministic=deterministic,
                traj_masks=traj_masks,
                kmeans_deterministic=kmeans_deterministic,
            )
        else:
            out = video

        out = out.unflatten(0, batch_shape)
        if out.dim() >= 4:
            return rearrange(out, "... c f h w -> ... f c h w")
        return out

    def get_loss(
        self,
        batch: BatchedExample,
        traj_masks: Int[Tensor, "batch frame height width"] | None = None,
    ) -> tuple[Float[Tensor, ""], dict[str, float | Float[Tensor, ""]]]:
        step = self.step_tracker.get_step()
        video = rearrange(batch[self.modality], "... f c h w -> (...) c f h w")
        x = video

        if self.cfg.train.gradient_checkpoint_autoencoder:
            encoder_output = checkpoint(
                self.autoencoder.encode_deterministic, x, traj_masks, use_reentrant=True
            )
        else:
            encoder_output = self.autoencoder.encode_deterministic(x, traj_masks=traj_masks)
        x = self.autoencoder.sample_latent(encoder_output.latent_dist, normalize=False)
        if self.flow is not None and self.time_sampler is not None:
            t, _ = self.time_sampler(
                x.size(0), num_variables=1, device=x.device)
            t = t.squeeze(1)
            x = self.flow.get_zt_from_eps_and_x(
                self.flow.sample_eps(x), x, unsqueeze_as(t, x)
            )
        else:
            t = None

        decoder_input = EncoderOutput(
            latent_dist=encoder_output.latent_dist,
            latent=x,
            trajectory_id=encoder_output.trajectory_id,
            video_id=encoder_output.video_id,
        )
        if self.cfg.train.gradient_checkpoint_autoencoder:
            reconstruction = checkpoint(self.autoencoder._decode, decoder_input, t, use_reentrant=True)
        else:
            reconstruction = self.autoencoder._decode(decoder_input, t)

        total_loss = 0.0
        log_losses = {}
        if self.losses is None:
            raise ValueError("No losses specified.")

        for k, l in self.losses.items():
            if isinstance(l, GAN):
                continue
            loss = l(
                video, reconstruction, encoder_output.latent_dist, channel_dim=-4, global_step=step
            )
            log_losses[k] = loss.detach().clone(
            ) if isinstance(loss, Tensor) else loss
            total_loss = total_loss + loss
        if not isinstance(total_loss, Tensor):
            raise ValueError("Total loss is not a tensor.")
        return total_loss, log_losses

    def training_step(
        self, batch: BatchedExample, batch_idx: int, dataloader_idx: int = 0
    ) -> Float[Tensor, ""] | None:
        """
        Main training step. Routes to GAN or standard training.

        Returns:
            - For standard training (automatic optimization): returns total_loss tensor
            - For GAN training (manual optimization): returns None (backward handled internally)
        """
        # Tell the data loader processes about the current step.
        self.step_tracker.set_step(self.global_step)
        step = self.step_tracker.get_step()
        # should be equal across ranks
        self.log("step_tracker/step", step, sync_dist=False)

        # Route to appropriate training step
        if self.discriminator is not None and self.gan_loss is not None:
            self._training_step_with_gan_loss(batch, batch_idx, step)
            return None # Manual optimization doesn't return loss
        else:
            return self._training_step_default(batch, batch_idx, step)

    def _training_step_default(
        self, batch: BatchedExample, batch_idx: int, step: int
    ) -> Float[Tensor, ""] | None:
        """Standard training step without GAN (automatic optimization).

        Returns:
            total_loss tensor for Lightning to call backward, or None if NaN detected.
        """
        total_loss, log_losses = self.get_loss(batch)

        # Check for NaN loss and skip the step if detected
        if torch.isnan(total_loss):
            print(f"[WARNING] NaN loss detected at step {step}. Skipping this step.", flush=True)
            return None

        # Don't sync training losses across GPUs — it forces a blocking
        # all-reduce every step and is the main DDP throughput killer.
        # Validation metrics still use sync_dist=True where needed.
        self.log_dict(
            {f"loss/{k}": v for k, v in log_losses.items()}, sync_dist=False)
        self.log("loss/total", total_loss, sync_dist=False)
        if (
            self.global_rank == 0
            and not DEBUG
            and step % self.trainer.log_every_n_steps == 0
            and (self.trainer.fit_loop.total_batch_idx + 1)
            % self.trainer.accumulate_grad_batches
            == 0
        ):
            # Print progress
            print(
                f"RANK 0: train step = {step}; loss = {total_loss:.6f};", flush=True)
        return total_loss

    def _training_step_with_gan_loss(
        self, batch: BatchedExample,
        batch_idx: int,
        step: int
    ) -> None:
        """GAN training step with manual optimization (alternating D/G updates).

        Handles backward passes internally via self.manual_backward().
        Does not return a loss (manual optimization mode).

        Properly supports gradient accumulation and scheduler stepping to
        match the behavior of Lightning's automatic optimization mode.
        """
        # Don't sync training losses — see _training_step_default comment.
        sync_dist = False

        # Get optimizers and schedulers
        gen_opt, disc_opt = self.optimizers()
        schedulers = self.lr_schedulers()
        if schedulers is not None and not isinstance(schedulers, (list, tuple)):
            schedulers = [schedulers]

        has_gen_scheduler = self.cfg.optimizer.scheduler is not None
        has_disc_scheduler = (
            self.cfg.optimizer.discriminator is not None
            and self.cfg.optimizer.discriminator.scheduler is not None
        )

        # Gradient accumulation bookkeeping
        accum_steps = int(self.trainer.accumulate_grad_batches)
        if accum_steps < 1:
            accum_steps = 1
        total_batch_idx = self.trainer.fit_loop.total_batch_idx
        is_accum_step = (total_batch_idx + 1) % accum_steps == 0

        video = rearrange(batch[self.modality], "... f c h w -> (...) c f h w")

        # ============ Forward pass (shared for both D and G) ============
        if self.cfg.train.gradient_checkpoint_autoencoder:
            encoder_output = checkpoint(
                self.autoencoder.encode_deterministic, video, None, use_reentrant=True
            )
        else:
            encoder_output = self.autoencoder.encode_deterministic(video)

        latent = self.autoencoder.sample_latent(encoder_output.latent_dist, normalize=False)

        if self.flow is not None and self.time_sampler is not None:
            t, _ = self.time_sampler(latent.size(0), num_variables=1, device=latent.device)
            t = t.squeeze(1)
            latent = self.flow.get_zt_from_eps_and_x(
                self.flow.sample_eps(latent), latent, unsqueeze_as(t, latent)
            )
        else:
            t = None

        decoder_input = EncoderOutput(
            latent_dist=encoder_output.latent_dist,
            latent=latent,
            trajectory_id=encoder_output.trajectory_id,
            video_id=encoder_output.video_id,
        )

        did_step_gen = False
        did_step_disc = False

        if self.cfg.train.gradient_checkpoint_autoencoder:
            reconstruction = checkpoint(self.autoencoder._decode, decoder_input, t, use_reentrant=True)
        else:
            reconstruction = self.autoencoder._decode(decoder_input, t)

        log_losses = {}
        disc_loss = None  # Initialize for logging
        total_gen_loss = None  # Initialize for logging
        # Use global training step for GAN scheduling (disc_start, etc.)
        gan_schedule_step = step
        gan_active = gan_schedule_step >= self.gan_loss.cfg.disc_start

        # ============ Update Discriminator ============
        if total_batch_idx % accum_steps == 0:
            disc_opt.zero_grad()

        d_update_freq = self.gan_loss.cfg.d_update_freq
        d_update_loss_threshold = self.gan_loss.cfg.d_update_loss_threshold
        should_update_disc = gan_active and (step % d_update_freq == 0)

        if should_update_disc:
            self.toggle_optimizer(disc_opt)
            # Note: toggle_optimizer already handles requires_grad toggling

            disc_loss, disc_info = self.gan_loss(
                video, reconstruction.detach(), latent_dist=None,
                channel_dim=-4, global_step=gan_schedule_step, for_discriminator=True,
                discriminator=self.discriminator,
                lecam_ema_real=self.lecam_ema_real,
                lecam_ema_fake=self.lecam_ema_fake,
            )
            if not torch.isnan(disc_loss) and disc_loss.requires_grad:
                if disc_loss > d_update_loss_threshold:  # tensor compare, no .item() CUDA sync
                    self.manual_backward(disc_loss / accum_steps)
                    if is_accum_step:
                        disc_clip = self.cfg.optimizer.discriminator.gradient_clip_val if self.cfg.optimizer.discriminator else None
                        if disc_clip is not None:
                            disc_algo = self.cfg.optimizer.discriminator.gradient_clip_algorithm
                            self.clip_gradients(disc_opt, gradient_clip_val=disc_clip, gradient_clip_algorithm=disc_algo)
                        disc_opt.step()
                        did_step_disc = True
            elif torch.isnan(disc_loss):
                print(f"[WARNING] NaN discriminator loss at step {step}. Skipping D update.", flush=True)

            for k, v in disc_info.items():
                log_losses[f"disc/{k}"] = v

            self.untoggle_optimizer(disc_opt)

        # ============ Update Generator (Autoencoder) ============
        self.toggle_optimizer(gen_opt)
        if total_batch_idx % accum_steps == 0:
            gen_opt.zero_grad()

        total_gen_loss = 0.0
        gan_reference_loss = 0.0
        if self.losses is None:
            raise ValueError("No losses specified.")

        for k, l in self.losses.items():
            if isinstance(l, GAN):
                continue
            loss = l(
                video, reconstruction, encoder_output.latent_dist,
                channel_dim=-4, global_step=step
            )
            log_losses[k] = loss.detach() if isinstance(loss, Tensor) else loss
            total_gen_loss = total_gen_loss + loss
            gan_reference_loss = gan_reference_loss + loss

        last_layer = self.autoencoder.final_layer.linear.weight
        for k, l in self.losses.items():
            if not isinstance(l, GAN):
                continue
            if not gan_active:
                continue
            loss, g_info = l(
                video, reconstruction, encoder_output.latent_dist,
                channel_dim=-4, global_step=gan_schedule_step, for_discriminator=False,
                rec_loss=gan_reference_loss, last_layer=last_layer,
                discriminator=self.discriminator,
            )
            for gk, gv in g_info.items():
                log_losses[f"gen/{gk}"] = gv
            log_losses[k] = loss.detach() if isinstance(loss, Tensor) else loss
            total_gen_loss = total_gen_loss + loss

        if torch.isnan(total_gen_loss):
            print(f"[WARNING] NaN generator loss at step {step}. Skipping G update.", flush=True)
        else:
            self.manual_backward(total_gen_loss / accum_steps)
            if is_accum_step:
                gen_clip = self.cfg.optimizer.gradient_clip_val
                if gen_clip is not None:
                    gen_algo = self.cfg.optimizer.gradient_clip_algorithm
                    self.clip_gradients(gen_opt, gradient_clip_val=gen_clip, gradient_clip_algorithm=gen_algo)
                gen_opt.step()
                did_step_gen = True
        self.untoggle_optimizer(gen_opt)

        # ============ Step schedulers ============
        # Step only scheduler(s) whose optimizer actually stepped.
        if is_accum_step and schedulers:
            sch_idx = 0
            if has_gen_scheduler:
                if did_step_gen and sch_idx < len(schedulers):
                    schedulers[sch_idx].step()
                sch_idx += 1
            if has_disc_scheduler:
                if did_step_disc and sch_idx < len(schedulers):
                    schedulers[sch_idx].step()

        # Log all losses (log the unscaled loss for readability)
        self.log_dict({f"loss/{k}": v for k, v in log_losses.items()}, sync_dist=sync_dist)
        self.log("loss/total_gen", total_gen_loss, sync_dist=sync_dist)
        if disc_loss is not None:
            self.log("loss/disc", disc_loss, sync_dist=sync_dist)

        if (
            self.global_rank == 0
            and not DEBUG
            and step % self.trainer.log_every_n_steps == 0
            and is_accum_step
        ):
            disc_loss_str = f"{disc_loss:.6f}" if disc_loss is not None else "N/A"
            print(
                f"RANK 0: train step = {step}; g_loss = {total_gen_loss:.6f}; d_loss = {disc_loss_str};",
                flush=True
            )

    # ------------------------------------------------------------------
    #  Checkpoint backward compatibility – old checkpoints stored the
    #  discriminator inside ``gan_loss_state_dict``.  Remap those keys
    #  into the new ``discriminator.*`` prefix so PL's normal state_dict
    #  loading picks them up.
    # ------------------------------------------------------------------

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        if self.discriminator is not None and "gan_loss_state_dict" in checkpoint:
            sd = checkpoint.get("state_dict", {})
            for k, v in checkpoint.pop("gan_loss_state_dict").items():
                # Old keys are e.g. "discriminator.head.0.weight" — already
                # prefixed with "discriminator." inside the GAN loss module.
                new_key = k if k.startswith("discriminator.") else f"discriminator.{k}"
                sd[new_key] = v
            checkpoint["state_dict"] = sd

    def configure_optimizers(self):
        """Configure optimizers. Returns two optimizers only for GAN training."""
        if not (self.discriminator is not None and self.gan_loss is not None):
            return super().configure_optimizers()

        # GAN training: dual optimizers (generator + discriminator)
        optimizers = []
        schedulers = []

        lr = self.get_base_lr()

        # Collect discriminator param ids to exclude from generator optimizer
        disc_param_ids = {
            id(p)
            for m in self.discriminator.trainable_modules()
            for p in m.parameters()
        }
        gen_params = [
            {
                "params": [p for p in self.parameters()
                           if p.requires_grad and id(p) not in disc_param_ids],
                "lr": lr,
                "name": "generator",
            }
        ]
        gen_opt = self.get_optimizer(gen_params, lr)
        optimizers.append(gen_opt)

        # Generator scheduler
        if self.cfg.optimizer.scheduler is not None:
            schedulers.append(self.get_lr_scheduler(gen_opt, self.cfg.optimizer.scheduler))

        # Discriminator optimizer
        disc_cfg = self.cfg.optimizer.discriminator
        if disc_cfg is not None:
            disc_lr = disc_cfg.lr
            if disc_cfg.scale_lr:
                disc_lr *= self.effective_batch_size
            disc_params = [
                p for m in self.discriminator.trainable_modules()
                for p in m.parameters()
            ]
            disc_opt = self.get_optimizer(disc_params, disc_lr, disc_cfg)
            optimizers.append(disc_opt)

            # Discriminator scheduler
            if disc_cfg.scheduler is not None:
                schedulers.append(self.get_lr_scheduler(disc_opt, disc_cfg.scheduler))
        else:
            raise ValueError("Discriminator optimizer config must be provided for GAN training.")

        print(f"GAN optimizers configured: gen_lr={lr}, disc_lr={disc_lr}")
        print(f"  Generator params: {sum(p.numel() for p in gen_opt.param_groups[0]['params']):,}")
        print(f"  Discriminator params: {sum(p.numel() for p in disc_params):,}")

        if schedulers:
            return optimizers, schedulers
        return optimizers
