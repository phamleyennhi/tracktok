from dataclasses import dataclass, field
from typing import Generic, Literal, TypeVar

from ..data_wrapper.data_wrapper import DataWrapperCfg
from ..model_wrapper.model_wrapper import ModelWrapperCfg
from ..type_extensions import FullPrecision, HalfPrecision, Modality, TorchCfg
from .distributed_strategy import DDPStrategyCfg, StrategyCfg


@dataclass
class CheckpointingCfg:
    # Not a path, since it could be something like wandb://...
    load: str | None
    every_n_train_steps: int
    every_n_train_steps_persistently: int | None = None
    save_top_k: int | None = None
    resume: bool = False
    save: bool = True
    init_from: str | None = None
    """Warm start: copy weights from another run's checkpoint before training.

    Only applies on a genuinely fresh start — once this run has a checkpoint of
    its own (array task 2+, or an explicit `load`), that always takes priority.
    Tensors whose shape does not match are skipped, so it works across related
    architectures. Unlike `load`, this never restores optimizer or step state.
    """


@dataclass
class TrainerCfg:
    max_epochs: int | None = None
    max_steps: int = -1
    val_check_interval: int | float | None = None
    limit_val_batches: int | float | None = None
    log_every_n_steps: int | None = None
    task_steps: int | None = None
    accumulate_grad_batches: int = 1
    precision: FullPrecision | HalfPrecision | None = None
    num_nodes: int = 1
    devices: int | Literal["auto"] = "auto"
    validate: bool = True
    profile: bool = False
    detect_anomaly: bool = False
    # Distributed strategy configuration (only used when distributed training is needed)
    distributed_strategy: StrategyCfg = field(default_factory=DDPStrategyCfg)
    model_summary_max_depth: int = 1


@dataclass
class WandbCfg:
    project: str
    entity: str | None = None
    activated: bool = True
    mode: Literal["online", "offline", "disabled"] = "offline"
    tags: list[str] | None = None


@dataclass
class LoggingCfg:
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    show_rank: bool = True  # Include rank information in multi-GPU setups


D = TypeVar("D", bound=DataWrapperCfg)
M = TypeVar("M", bound=ModelWrapperCfg)


@dataclass
class RunnerCfg(Generic[D, M]):
    data_wrapper: D
    model_wrapper: M
    modalities: list[Modality]
    mode: Literal["train", "val", "test"]
    checkpointing: CheckpointingCfg
    trainer: TrainerCfg
    seed: int | None
    torch: TorchCfg
    wandb: WandbCfg
    logging: LoggingCfg = field(default_factory=LoggingCfg)
