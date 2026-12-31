import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Generic, get_args, Literal, TYPE_CHECKING, TypeVar, Dict

import torch
from jaxtyping import Float
from lightning.pytorch import LightningModule
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.strategies import FSDPStrategy

try:
    from lightning.pytorch.strategies import DeepSpeedStrategy
except ImportError:
    # DeepSpeedStrategy might not be available in all installations
    DeepSpeedStrategy = None
from torch import nn, optim, Tensor
from torchmetrics import MetricCollection

if TYPE_CHECKING:
    # NOTE to avoid circular import wrapper -> datamodule -> evaluation -> wrapper
    from src.data_wrapper.data_wrapper import DataWrapper

from src.type_extensions import (
    BatchedEvaluationExample,
    FullPrecision,
    Modality,
    TorchCfg,
)

from ..misc.LocalLogger import LocalLogger
from ..misc.nn_module_tools import convert_to_buffer
from ..misc.step_tracker import StepTracker


@dataclass
class LRSchedulerCfg:
    name: str
    interval: Literal["epoch", "step"] = "step"
    frequency: int = 1
    monitor: str | None = None
    kwargs: Dict[str, Any] | None = None


@dataclass
class DiscriminatorOptimizerCfg:
    name: str
    lr: float
    scale_lr: bool = False
    kwargs: Dict[str, Any] | None = None
    scheduler: LRSchedulerCfg | None = None
    gradient_clip_val: float | int | None = None
    gradient_clip_algorithm: Literal["value", "norm"] = "norm"


@dataclass
class OptimizerCfg:
    # generator optimizer
    name: str
    lr: float
    scale_lr: bool = False
    kwargs: Dict[str, Any] | None = None
    scheduler: LRSchedulerCfg | None = None
    gradient_clip_val: float | int | None = None
    gradient_clip_algorithm: Literal["value", "norm"] = "norm"

    discriminator: DiscriminatorOptimizerCfg | None = None

@dataclass
class ModelWrapperCfg:
    optimizer: OptimizerCfg | None = None


T = TypeVar("T", bound=ModelWrapperCfg)


class ModelWrapper(LightningModule, ABC, Generic[T]):
    cfg: T
    logger: LocalLogger | WandbLogger
    step_tracker: StepTracker
    torch_cfg: TorchCfg

    def __init__(
        self, cfg: T, modality_channels: dict[Modality, int], torch_cfg: TorchCfg
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.modalities = sorted(modality_channels.keys())
        self.modality_channels = modality_channels
        self.torch_cfg = torch_cfg
        # Track steps consistently across model and data
        self.step_tracker = StepTracker()
        # At setup time: register Evaluation Metrics (torch.nn.Modules)
        # in LightningModule for device management, but NOT for checkpointing!
        self.evaluation_metrics: Mapping[
            Literal["val", "test"], Mapping[str, MetricCollection]
        ] = nn.ModuleDict()
        self.evaluation_metrics.eval()

    def setup(self, stage: str) -> None:
        # Set torch settings for subprocesses (DDP, etc.)
        if self.torch_cfg.float32_matmul_precision is not None:
            torch.set_float32_matmul_precision(self.torch_cfg.float32_matmul_precision)
        torch.backends.cudnn.benchmark = self.torch_cfg.cudnn_benchmark

        self.register_evaluation_metrics()
        return super().setup(stage)

    def register_evaluation_metrics(self) -> None:
        if not hasattr(self.trainer, "datamodule") or self.trainer.datamodule is None:
            raise ValueError(
                "Cannot register metrics without DataModule attached to trainer."
            )
        data_wrapper: "DataWrapper" = self.trainer.datamodule
        self.evaluation_metrics.update(data_wrapper.metrics)
        # NOTE ensure that metric states and parameters are not saved in state_dict
        # NOTE this assumes that metrics do not need states to be checkpointed
        # which is usually true for validation and test metrics
        convert_to_buffer(self.evaluation_metrics, persistent=False)

    @abstractmethod
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        pass

    @abstractmethod
    def training_step(
        self, *args: Any, batch_idx: int, dataloader_idx: int = 0, **kwargs: Any
    ) -> Float[Tensor, ""]:
        pass

    def test_step(
        self, batch: BatchedEvaluationExample, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        # Call test method of corresponding evaluation
        # TODO use dataloader_idx instead of id in batch
        data_wrapper: "DataWrapper" = self.trainer.datamodule
        data_wrapper.test_data[batch["id"]].test(self, batch["data"], batch_idx)

    def on_test_epoch_end(self) -> None:
        # TODO can we find a better solution for this?
        if hasattr(self.trainer, "datamodule") and self.trainer.datamodule is not None:
            data_wrapper: "DataWrapper" = self.trainer.datamodule
            if data_wrapper.test_data is not None:
                for evaluation in data_wrapper.test_data.values():
                    evaluation.on_epoch_end(self)
        if "test" in self.evaluation_metrics:
            for evaluation in self.evaluation_metrics["test"].values():
                evaluation.reset()

    def validation_step(
        self, batch: BatchedEvaluationExample, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        # Call validation method of corresponding evaluation
        # TODO use dataloader_idx instead of id in batch
        data_wrapper: "DataWrapper" = self.trainer.datamodule
        data_wrapper.val_data[batch["id"]].validate(self, batch["data"], batch_idx)

    def on_validation_epoch_end(self) -> None:
        # TODO can we find a better solution for this?
        if hasattr(self.trainer, "datamodule") and self.trainer.datamodule is not None:
            data_wrapper: "DataWrapper" = self.trainer.datamodule
            if data_wrapper.val_data is not None:
                for evaluation in data_wrapper.val_data.values():
                    evaluation.on_epoch_end(self)
        if "val" in self.evaluation_metrics:
            for evaluation in self.evaluation_metrics["val"].values():
                evaluation.reset()

    @property
    def effective_batch_size(self) -> int:
        data_wrapper: "DataWrapper" = self.trainer.datamodule
        # assumes one fixed batch_size for all train dataloaders!
        return (
            self.trainer.accumulate_grad_batches
            * self.trainer.num_devices
            * self.trainer.num_nodes
            * data_wrapper.cfg.data_loader.train.batch_size
        )

    @property
    def num_training_steps_per_epoch(self) -> int:
        self.trainer.fit_loop.setup_data()
        dataset_size = len(self.trainer.train_dataloader)
        num_steps = dataset_size // self.trainer.accumulate_grad_batches
        return num_steps

    @property
    def num_training_steps(self) -> int:
        if self.trainer.max_steps > -1:
            return self.trainer.max_steps
        return self.trainer.max_epochs * self.num_training_steps_per_epoch

    def get_parameter_groups(self, base_lr: float) -> list[dict[str, Any]]:
        """
        Return parameter groups with potentially different learning rates.
        Default implementation returns all parameters with the base learning rate.

        Args:
            base_lr: The base learning rate from optimizer config

        Returns:
            List of parameter group dictionaries, each containing:
            - 'params': list of parameters
            - 'lr': learning rate for this group
            - 'name': optional name for logging/debugging
        """
        return [
            {
                "params": [p for p in self.parameters() if p.requires_grad],
                "lr": base_lr,
                "name": "all_params",
            }
        ]

    def get_base_lr(self) -> float:
        """Calculate base learning rate with optional scaling."""
        if self.cfg.optimizer is None:
            raise ValueError("No optimizer config")
        lr = self.cfg.optimizer.lr
        if self.cfg.optimizer.scale_lr:
            lr *= self.effective_batch_size
        return lr

    def get_optimizer(
        self,
        params,
        lr: float,
        cfg: "OptimizerCfg | DiscriminatorOptimizerCfg | None" = None,
    ) -> optim.Optimizer:
        """
        Create an optimizer with the given parameters and learning rate.

        Args:
            params: Parameters to optimize (iterable or list of param groups)
            lr: Learning rate
            cfg: Optimizer config (defaults to self.cfg.optimizer)

        Returns:
            Configured optimizer
        """
        if cfg is None:
            cfg = self.cfg.optimizer
        if cfg is None:
            raise ValueError("No optimizer config")

        kwargs = {} if cfg.kwargs is None else dict(cfg.kwargs)
        opt_class = getattr(optim, cfg.name)
        opt_signature = inspect.signature(opt_class)

        # Handle eps for half precision stability
        if "eps" in opt_signature.parameters.keys():
            kwargs |= dict(
                eps=(
                    1.0e-8
                    if self.trainer.precision in get_args(FullPrecision)
                    else 1.0e-7
                )
            )

        return opt_class(params, lr=lr, **kwargs)

    def get_lr_scheduler(
        self,
        optimizer: optim.Optimizer,
        cfg: LRSchedulerCfg,
    ) -> dict[str, Any]:
        """
        Create a learning rate scheduler config dict for Lightning.

        Args:
            optimizer: The optimizer to schedule
            cfg: Scheduler configuration

        Returns:
            Scheduler config dict for Lightning
        """
        scheduler_dict = {
            "scheduler": getattr(optim.lr_scheduler, cfg.name)(
                optimizer, **(cfg.kwargs if cfg.kwargs is not None else {})
            ),
            "interval": cfg.interval,
            "frequency": cfg.frequency,
        }
        if cfg.monitor is not None:
            scheduler_dict["monitor"] = cfg.monitor
        return scheduler_dict

    def configure_optimizers(self):
        """Configure optimizer and optional scheduler."""
        if self.cfg.optimizer is None:
            raise ValueError("Configuring optimizer without optimizer config")

        lr = self.get_base_lr()
        param_groups = self.get_parameter_groups(lr)
        opt = self.get_optimizer(param_groups, lr)

        res = {"optimizer": opt}
        if self.cfg.optimizer.scheduler is not None:
            res["lr_scheduler"] = self.get_lr_scheduler(opt, self.cfg.optimizer.scheduler)
        return res

    def optimizer_zero_grad(self, epoch, batch_idx, optimizer):
        optimizer.zero_grad(set_to_none=True)

    def is_using_sharded_strategy(self) -> bool:
        """
        Check if we're using a sharded distributed strategy (FSDP or DeepSpeed).

        Returns:
            True if using FSDPStrategy or DeepSpeedStrategy, False otherwise
        """
        # During load_from_checkpoint(), Lightning may call configure_model()
        # before attaching a Trainer to the module.
        trainer = getattr(self, "_trainer", None)
        if trainer is None or not hasattr(trainer, "strategy"):
            return False

        strategy = trainer.strategy

        # Check for FSDP
        if isinstance(strategy, FSDPStrategy):
            return True

        # Check for DeepSpeed if available
        if DeepSpeedStrategy is not None and isinstance(strategy, DeepSpeedStrategy):
            return True

        return False

    def apply_fsdp_scalar_parameter_fix(self) -> None:
        """
        Apply FSDP scalar parameter fix to this module (self).

        This method applies the FSDP scalar parameter compatibility fix to the current
        LightningModule instance. Since LightningModule inherits from nn.Module, this
        will fix all scalar parameters and buffers in all submodules.

        Only applies the fix if a sharded strategy is being used.
        """
        if self.is_using_sharded_strategy():
            from src.misc.nn_module_tools import fix_scalar_parameters_for_fsdp

            fix_scalar_parameters_for_fsdp(self)

    @staticmethod
    def get_fsdp_auto_wrap_policy(
        cfg: T,
    ) -> set[type[nn.Module]] | Callable[[nn.Module, bool, int], bool] | None:
        """Get the FSDP auto wrap policy for this model."""
        return None
