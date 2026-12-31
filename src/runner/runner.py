import json
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Generic, TypeVar

import hydra
import torch
import wandb
from colorama import Fore
from lightning.fabric.plugins.environments.slurm import SLURMEnvironment
from lightning.pytorch import seed_everything, strategies, Trainer
from lightning.pytorch.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    ModelSummary,
)
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.profilers import AdvancedProfiler

from src.data_wrapper import Dataset, DataWrapper
from src.env import DEBUG
from src.misc.LocalLogger import LocalLogger
from src.misc.nn_module_tools import load_checkpoint, load_compatible_state_dict
from src.misc.wandb_tools import update_checkpoint_path
from src.model_wrapper import DenoiserModelWrapperCfg, ModelWrapper
from src.type_extensions import ConditioningCfg

from .distributed_strategy import get_distributed_strategy

from .runner_config import RunnerCfg


def cyan(text: str) -> str:
    return f"{Fore.CYAN}{text}{Fore.RESET}"


T = TypeVar("T", bound=RunnerCfg)
D = TypeVar("D", bound=DataWrapper)
M = TypeVar("M", bound=ModelWrapper)


class Runner(Generic[T, D, M], ABC):
    def __init__(self, cfg: T) -> None:
        super().__init__()
        self.cfg = cfg
        self.logger = self._setup_logging(cfg.logging)

    def _setup_logging(self, logging_cfg) -> logging.Logger:
        """Set up logging with the specified configuration."""
        logger = logging.getLogger(self.__class__.__name__)

        # Only configure if not already configured to avoid duplicate handlers
        if not logger.handlers:
            handler = logging.StreamHandler()

            # Add rank information if in distributed setting
            format_str = logging_cfg.format
            if logging_cfg.show_rank:
                try:
                    import torch.distributed as dist

                    if dist.is_available() and dist.is_initialized():
                        rank = dist.get_rank()
                        format_str = f"[Rank {rank}] {format_str}"
                except (ImportError, RuntimeError):
                    # Not in distributed setting or torch not available
                    pass

            formatter = logging.Formatter(format_str)
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(getattr(logging, logging_cfg.level))

        return logger

    @property
    @abstractmethod
    def data_wrapper(self) -> type[D]:
        pass

    @property
    @abstractmethod
    def model_wrapper(self) -> type[M]:
        pass

    @staticmethod
    def load_global_step(checkpoint_path: Path | str) -> int:
        # Only rank 0 loads the checkpoint to avoid memory issues
        if SLURMEnvironment.detect():
            import torch.distributed as dist

            # Check if distributed is available and initialized
            if dist.is_available() and dist.is_initialized():
                if dist.get_rank() == 0:
                    step = torch.load(checkpoint_path, map_location="cpu")[
                        "global_step"
                    ]
                    step_tensor = torch.tensor(step, dtype=torch.long)
                else:
                    step_tensor = torch.tensor(0, dtype=torch.long)

                # Broadcast step from rank 0 to all other ranks
                dist.broadcast(step_tensor, src=0)
                return int(step_tensor.item())

        # Single process case (either no SLURM or SLURM without distributed)
        return torch.load(checkpoint_path, map_location="cpu")["global_step"]

    def _warm_start(self, model: M, init_from: str, project: str) -> None:
        """Copy shape-compatible weights from another run's checkpoint.

        Weights only — no optimizer, scheduler, or step state — so training
        starts at step 0 with the donor run's parameters.
        """
        init_path = update_checkpoint_path(init_from, project)
        if init_path is None or not Path(init_path).exists():
            raise FileNotFoundError(
                f"checkpointing.init_from points at a missing checkpoint: {init_path}"
            )

        report = load_compatible_state_dict(model, load_checkpoint(Path(init_path)))
        self.logger.info(f"Warm start from {init_path}")
        self.logger.info(
            f"  loaded {len(report['loaded'])} tensors; "
            f"{len(report['shape_mismatch'])} shape mismatches, "
            f"{len(report['missing'])} not in checkpoint, "
            f"{len(report['unexpected'])} unused checkpoint keys"
        )
        # These are the tensors that keep their fresh init — the whole point of
        # a cross-architecture warm start, so make them impossible to miss.
        for entry in report["shape_mismatch"]:
            self.logger.info(f"  randomly initialized (shape mismatch): {entry}")
        for key in report["missing"]:
            self.logger.info(f"  randomly initialized (absent from donor): {key}")

    def validate_config(self) -> None:
        """Validate configuration for compatibility. Override in subclasses for specific checks."""
        cfg = self.cfg
        strategy = cfg.trainer.distributed_strategy

        # Check local inputs before initializing W&B, expensive models or video indexes.
        inputs = {}
        if cfg.checkpointing.load and not cfg.checkpointing.load.startswith("wandb://"):
            inputs["checkpointing.load"] = Path(cfg.checkpointing.load)
        if isinstance(cfg.model_wrapper, DenoiserModelWrapperCfg):
            ae = cfg.model_wrapper.autoencoder
            inputs["model_wrapper.autoencoder.checkpoint_path"] = ae.checkpoint_path
            inputs["model_wrapper.autoencoder.model.autoencoder.stats_path"] = ae.model.autoencoder.stats_path
        missing = [f"{key}={path}" for key, path in inputs.items() if path is not None and not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing input files. See README.md under Checkpoints or override these paths:\n"
                + "\n".join(missing)
            )

        # FSDP-specific validations
        if strategy.name == "fsdp":
            # Check for incompatible configurations
            if cfg.torch.float32_matmul_precision == "highest":
                raise ValueError(
                    "FSDPStrategy may have issues with float32_matmul_precision='highest'. "
                    "Consider using 'high' or 'medium' instead."
                )

            # Warn about potential issues
            if cfg.trainer.precision not in [
                "bf16-mixed",
                "16-mixed",
                "bf16-true",
                "16-true",
            ]:
                self.logger.warning(
                    "FSDPStrategy works best with mixed precision training. "
                    "Current precision: %s",
                    cfg.trainer.precision,
                )

    def run(self) -> None:
        cfg = self.cfg

        # Validate configuration early
        self.validate_config()

        if cfg.seed is not None:
            seed_everything(cfg.seed, workers=True)

        # Set torch variables
        if cfg.torch.float32_matmul_precision is not None:
            torch.set_float32_matmul_precision(
                cfg.torch.float32_matmul_precision)
        torch.backends.cudnn.benchmark = cfg.torch.cudnn_benchmark

        # Set up the output directory.
        output_dir = Path(
            hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"]
        )
        self.logger.info("Saving outputs to %s", output_dir)

        # Set up logging with wandb.
        callbacks = []
        if cfg.wandb.activated:
            logger = WandbLogger(
                project=cfg.wandb.project,
                mode=cfg.wandb.mode,
                name=f"{output_dir.parent.name} ({output_dir.name})",
                id=f"{output_dir.parent.name}_{output_dir.name}",
                tags=cfg.wandb.tags,
                log_model=False,
                save_dir=output_dir,
                config=asdict(cfg),
                entity=cfg.wandb.entity,
            )
            callbacks.append(LearningRateMonitor("step", True))

            # On rank != 0, wandb.run is None.
            if wandb.run is not None:
                wandb.run.log_code("src")
        else:
            logger = LocalLogger(output_dir)

        # Set up checkpointing.
        checkpoint_dir = output_dir / "checkpoints"
        if cfg.mode == "train" and cfg.checkpointing.save:
            # Equal intervals need one callback. Lightning keys checkpoint
            # callbacks by interval and rejects two with identical schedules.
            persistent = cfg.checkpointing.every_n_train_steps_persistently
            keep_all = persistent == cfg.checkpointing.every_n_train_steps
            # Always checkpoint and continue from last state
            callbacks.append(
                ModelCheckpoint(
                    checkpoint_dir,
                    save_last=True,
                    save_top_k=-1 if keep_all else 1,
                    every_n_train_steps=cfg.checkpointing.every_n_train_steps,
                    save_on_train_epoch_end=False,
                )
            )
            if persistent is not None and not keep_all:
                callbacks.append(
                    ModelCheckpoint(
                        checkpoint_dir,
                        save_last=False,
                        save_top_k=-1,
                        every_n_train_steps=cfg.checkpointing.every_n_train_steps_persistently,
                        save_on_train_epoch_end=False,
                    )
                )
            if cfg.checkpointing.save_top_k is not None:
                # For safety checkpoint top-k w.r.t. total loss
                callbacks.append(
                    ModelCheckpoint(
                        checkpoint_dir,
                        filename="epoch={epoch}-step={step}-loss={loss/total:.4f}",
                        monitor="loss/total",
                        save_last=False,
                        save_top_k=cfg.checkpointing.save_top_k,
                        auto_insert_metric_name=False,
                        every_n_train_steps=cfg.checkpointing.every_n_train_steps,
                        save_on_train_epoch_end=False,
                    )
                )

        # Prepare the checkpoint for loading.
        if cfg.checkpointing.load is not None:
            # Explicit checkpoint path takes priority over last.ckpt
            checkpoint_path = update_checkpoint_path(
                cfg.checkpointing.load, cfg.wandb.project
            )
            resume = cfg.checkpointing.resume
        elif os.path.exists(checkpoint_dir / "last.ckpt"):
            checkpoint_path = checkpoint_dir / "last.ckpt"
            resume = True
        else:
            checkpoint_path = None
            resume = cfg.checkpointing.resume
        if cfg.mode in ("val", "test") and checkpoint_path is None:
            raise ValueError(
                f"mode={cfg.mode} needs weights to evaluate, but checkpointing.load is not set and "
                f"{checkpoint_dir / 'last.ckpt'} does not exist; pass checkpointing.load=<checkpoint>."
            )

        step = 0
        lightning_checkpoint_available = (
            checkpoint_path is not None and checkpoint_path.suffix == ".ckpt"
        )

        if cfg.mode == "train" and lightning_checkpoint_available:
            step = self.load_global_step(checkpoint_path)

        # TODO this might not be correct if there are datasets with missing modalities
        # For multiple datasets, use the first training dataset to get modality channels
        # (all datasets should have the same modality structure)
        if not cfg.data_wrapper.data.train:
            raise ValueError("No training datasets configured")

        first_dataset_name = next(iter(cfg.data_wrapper.data.train.keys()))
        first_dataset_cfg = cfg.data_wrapper.data.train[first_dataset_name].dataset
        modality_channels = Dataset.get_modality_channels(
            first_dataset_cfg, self.cfg.modalities
        )

        max_steps = cfg.trainer.max_steps
        if cfg.trainer.task_steps is not None:
            # Compute max steps in case of task arrays
            max_task_steps = step + cfg.trainer.task_steps
            max_steps = (
                max_task_steps
                if max_steps == -1
                else min(max_task_steps, cfg.trainer.max_steps)
            )

        plugins = []
        if cfg.trainer.num_nodes > 1 and SLURMEnvironment.detect():
            # Only use Lightning's SLURM environment for true multi-node jobs.
            # On single-node multi-GPU jobs we let Lightning spawn local DDP
            # workers itself, otherwise it can lock into a world size of 1.
            plugins.append(SLURMEnvironment(auto_requeue=False))

        # Determine if we should use distributed strategy
        should_use_distributed = cfg.trainer.num_nodes > 1
        devices_to_use = cfg.trainer.devices

        if not should_use_distributed:
            if cfg.trainer.devices != "auto":
                # If devices is an integer > 1, use distributed
                if isinstance(cfg.trainer.devices, int) and cfg.trainer.devices > 1:
                    should_use_distributed = True
            elif torch.cuda.is_available() and torch.cuda.device_count() > 1:
                # When using auto with multiple GPUs, explicitly set devices to GPU count
                # and enable distributed training
                should_use_distributed = True
                devices_to_use = torch.cuda.device_count()

        if should_use_distributed:
            # Use the new distributed strategy system
            strategy = get_distributed_strategy(
                cfg.trainer.distributed_strategy,
                self.model_wrapper.get_fsdp_auto_wrap_policy(
                    cfg.model_wrapper),
            )
            # When using GAN training (manual optimization), not all
            # parameters participate in every backward pass.  DDP needs
            # find_unused_parameters=True to handle this gracefully.
            has_discriminator = (
                hasattr(cfg.model_wrapper, "discriminator")
                and cfg.model_wrapper.discriminator is not None
            )
            if has_discriminator and isinstance(strategy, strategies.DDPStrategy):
                strategy._ddp_kwargs["find_unused_parameters"] = True
        else:
            strategy = "auto"

        callbacks.append(ModelSummary(
            max_depth=cfg.trainer.model_summary_max_depth))
        model_losses = getattr(cfg.model_wrapper, "loss", None)
        gan_loss_configured = bool(model_losses) and "gan" in model_losses
        trainer = Trainer(
            accelerator="gpu",
            strategy=strategy,
            logger=logger,
            devices=devices_to_use,
            num_nodes=cfg.trainer.num_nodes,
            precision=cfg.trainer.precision,
            callbacks=callbacks,
            limit_val_batches=(
                cfg.trainer.limit_val_batches if cfg.trainer.validate else 0
            ),
            val_check_interval=(
                cfg.trainer.val_check_interval if cfg.trainer.validate else None
            ),
            check_val_every_n_epoch=None,
            log_every_n_steps=cfg.trainer.log_every_n_steps,
            enable_checkpointing=cfg.checkpointing.save,
            enable_progress_bar=DEBUG or cfg.mode != "train",
            accumulate_grad_batches=cfg.trainer.accumulate_grad_batches,
            # Disable trainer-level gradient clipping when GAN loss is present,
            # because GAN requires manual optimization which is incompatible
            # with Trainer(gradient_clip_val=...). Clipping is handled manually
            # in the GAN training step instead.
            # NOTE `loss` is optional: model wrappers with a fixed objective
            # (e.g. the AR's cross-entropy) do not configure one.
            gradient_clip_val=(
                None if gan_loss_configured
                else cfg.model_wrapper.optimizer.gradient_clip_val
            ),
            gradient_clip_algorithm=(
                None if gan_loss_configured
                else cfg.model_wrapper.optimizer.gradient_clip_algorithm
            ),
            max_epochs=cfg.trainer.max_epochs,
            max_steps=max_steps,
            profiler=(
                AdvancedProfiler(dirpath=output_dir, filename="profile")
                if cfg.trainer.profile
                else None
            ),
            detect_anomaly=cfg.trainer.detect_anomaly,
            plugins=plugins,
        )

        # Create model wrapper - actual model creation happens in configure_model() hook
        if cfg.mode == "train" and lightning_checkpoint_available and not resume:
            # Just load model weights but no optimizer state
            model = self.model_wrapper.load_from_checkpoint(
                checkpoint_path,
                cfg=cfg.model_wrapper,
                modality_channels=modality_channels,
                torch_cfg=cfg.torch,
                strict=False,
                map_location="cpu",
            )
        else:
            model = self.model_wrapper(
                cfg.model_wrapper, modality_channels, cfg.torch)
            if checkpoint_path is not None and checkpoint_path.suffix != ".ckpt":
                assert not resume, "Cannot resume from state_dict only"
                state_dict = load_checkpoint(checkpoint_path)
                model.load_state_dict(state_dict, strict=False)

        # Warm start from another run's checkpoint. Deliberately gated on
        # `checkpoint_path is None`: as soon as this run has a checkpoint of its
        # own (array task 2+ picks up last.ckpt, or `load` names one), that wins
        # and the warm start is skipped — otherwise every array task would
        # restart from the donor weights.
        if (
            cfg.mode == "train"
            and cfg.checkpointing.init_from is not None
            and checkpoint_path is None
        ):
            self._warm_start(model, cfg.checkpointing.init_from, cfg.wandb.project)

        # step_tracker allows the current step to be shared with the data loader processes.
        data_wrapper = self.data_wrapper(
            cfg.data_wrapper,
            (
                cfg.model_wrapper.conditioning
                if isinstance(cfg.model_wrapper, DenoiserModelWrapperCfg)
                else ConditioningCfg()
            ),
            self.cfg.modalities,
            model.step_tracker,
        )

        if cfg.mode == "train":
            trainer.fit(
                model,
                datamodule=data_wrapper,
                ckpt_path=checkpoint_path if resume else None,
            )
        elif cfg.mode in ("val", "test"):
            run = trainer.validate if cfg.mode == "val" else trainer.test
            metrics = run(
                model,
                datamodule=data_wrapper,
                ckpt_path=checkpoint_path if lightning_checkpoint_available else None,
            )
            metrics = {
                k: v for d in metrics for k, v in d.items()
            }  # merge list of dicts
            if metrics and trainer.is_global_zero:
                # <run dir>/<mode>/<UTC timestamp>.json
                metric_fname = datetime.now(timezone.utc).strftime(
                    "%Y-%m-%d_%H-%M-%S-%f"
                )[:-3]
                metrics_path = output_dir / cfg.mode / f"{metric_fname}.json"
                metrics_path.parent.mkdir(exist_ok=True, parents=True)
                with metrics_path.open("w") as f:
                    json.dump(metrics, f, indent=4, sort_keys=True)
        else:
            raise ValueError(f"Unknown mode {cfg.mode}")
