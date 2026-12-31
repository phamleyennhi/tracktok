import os
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Generic, Literal, TypeVar

from lightning.pytorch import LightningDataModule
from src.env import DEBUG
from src.type_extensions import ConditioningCfg, Modality, Split

from torch.nn import ModuleDict
from torch.utils.data import DataLoader, default_collate

from ..misc.step_tracker import StepTracker
from .dataset import Dataset, DatasetCfg, get_dataset, UncompressedDatasetCfg
from .evaluation.evaluation import Evaluation, EvaluationCfg


@dataclass
class DataLoaderStageCfg:
    batch_size: int
    num_workers: int
    persistent_workers: bool
    pin_memory: bool = False
    prefetch_factor: int | None = None


D = TypeVar("D", bound=DatasetCfg)


@dataclass
class StageDataCfg(Generic[D]):
    dataset: D
    loader: DataLoaderStageCfg | None = None
    split: Split | None = None


@dataclass
class DataLoaderCfg:
    train: DataLoaderStageCfg | None = None
    val: DataLoaderStageCfg | None = None
    test: DataLoaderStageCfg | None = None


@dataclass
class DataCfg:
    # Multiple training datasets supported
    train: dict[str, StageDataCfg[DatasetCfg]]
    # Multiple validation/test datasets supported for cartesian product with evaluations
    # NOTE these are assumed to be UncompressedDatasetCfg, but DatasetCfg because of Registry + dacite (for now)
    val: dict[str, StageDataCfg[DatasetCfg]] = field(default_factory=dict)
    test: dict[str, StageDataCfg[DatasetCfg]] = field(default_factory=dict)


E = TypeVar("E", bound=EvaluationCfg)


@dataclass
class DataWrapperCfg(Generic[E]):
    data: DataCfg
    data_loader: DataLoaderCfg  # Fallback loader configs - always required
    # avoid None default values due to dacite bug
    validations: dict[str, E] = field(default_factory=dict)
    tests: dict[str, E] = field(default_factory=dict)


T = TypeVar("T", bound=DataWrapperCfg)


class DataWrapper(LightningDataModule, Generic[T, E], ABC):
    train_data: OrderedDict[str, Dataset] | None
    val_data: dict[str, Evaluation] | None
    test_data: dict[str, Evaluation] | None

    def __init__(
        self,
        cfg: T,
        conditioning: ConditioningCfg,
        modalities: list[Modality],
        step_tracker: StepTracker | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.conditioning = conditioning
        self.modalities = modalities
        self.step_tracker = step_tracker
        self.train_data = None
        self.val_data = None
        self.test_data = None

    @abstractmethod
    def get_evaluation(
        self,
        cfg: E,
        tag: str,
        dataset: Dataset,
        deterministic: bool = False,
    ) -> Evaluation:
        pass

    @staticmethod
    def id_collate(
        batch: Sequence[Any],
        id: Any,
        collate: Callable[[Sequence[Any]], Any] = default_collate,
    ) -> dict:
        res = collate(batch)
        return dict(id=id, data=res)

    @staticmethod
    def get_persistent(loader_cfg: DataLoaderStageCfg) -> bool | None:
        return None if loader_cfg.num_workers == 0 else loader_cfg.persistent_workers

    @staticmethod
    def _effective_num_workers(requested: int) -> int:
        """Cap num_workers per rank to avoid CPU over-subscription under DDP.

        With N GPUs and W workers per rank, total workers = N*W.  When the
        SLURM allocation provides C CPUs total, each rank should use at most
        C // N workers to avoid massive context-switch overhead.
        """
        try:
            cpus = len(os.sched_getaffinity(0))  # CPUs visible to this process
        except (AttributeError, OSError):
            cpus = os.cpu_count() or requested
        # Leave 1 CPU free for the main process / DDP comms thread
        cap = max(1, cpus - 1)
        effective = min(requested, cap)
        if effective < requested:
            import torch.distributed as dist
            rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
            if rank == 0:
                print(
                    f"DataLoader: capping num_workers {requested} → {effective} "
                    f"(visible CPUs={cpus})",
                    flush=True,
                )
        return effective

    def setup_train_data(self):
        # Support multiple training datasets - create OrderedDict with sorted keys
        if not self.cfg.data.train:
            raise ValueError("No training datasets configured")

        self.train_data = OrderedDict()
        # Insert datasets in sorted order for deterministic dataloader_idx mapping
        for dataset_name in sorted(self.cfg.data.train.keys()):
            stage_cfg = self.cfg.data.train[dataset_name]
            dataset = get_dataset(
                stage_cfg.dataset, self.conditioning, self.modalities, "train"
            )
            self.train_data[dataset_name] = dataset

    def setup_eval_data(
        self,
        split: Literal["val", "test"],
        eval_configs: dict[str, E],
        datasets_config: dict[str, StageDataCfg],
        deterministic: bool = False,
    ) -> dict[str, Evaluation]:
        """
        Helper function to set up evaluation data for validation or testing.
        Creates cartesian product of datasets x evaluations.
        """
        if not eval_configs:
            return {}

        eval_data = {}
        # Use stage-specific datasets if provided, otherwise fall back to training datasets
        datasets_to_use = datasets_config if datasets_config else self.cfg.data.train

        for dataset_name, stage_cfg in datasets_to_use.items():
            # For each dataset, create all evaluations
            for eval_name, eval_cfg in eval_configs.items():
                dataset_split = (
                    eval_cfg.dataset_split
                    or stage_cfg.split
                    or getattr(stage_cfg.dataset, "split", None)
                    or split
                )
                dataset = get_dataset(
                    stage_cfg.dataset,
                    self.conditioning,
                    self.modalities,
                    dataset_split,
                    deterministic=deterministic,
                )
                # Create combined key: dataset_name/eval_name
                combined_key = f"{dataset_name}/{eval_name}"
                eval_data[combined_key] = self.get_evaluation(
                    eval_cfg, combined_key, dataset, deterministic=deterministic
                )
        return eval_data

    def setup_val_data(self):
        self.val_data = self.setup_eval_data(
            split="val",
            eval_configs=self.cfg.validations,
            datasets_config=self.cfg.data.val,
            deterministic=False,
        )

    def setup_test_data(self):
        self.test_data = self.setup_eval_data(
            split="test",
            eval_configs=self.cfg.tests,
            datasets_config=self.cfg.data.test,
            deterministic=True,
        )

    def setup(self, stage: str):
        if stage == "fit":
            self.setup_train_data()
            self.setup_val_data()
        elif stage == "validate":
            self.setup_val_data()
        elif stage == "test":
            self.setup_test_data()
        # TODO add predict

    @property
    def metrics(self) -> dict[str, ModuleDict]:
        """ModuleDict is a Mapping from string to MetricCollection"""
        if self.val_data is None and self.test_data is None:
            raise ValueError("Neither val_data nor test_data setup yet")
        metrics = {}
        if self.val_data is not None:
            metrics["val"] = ModuleDict(
                {k: v.metrics for k, v in self.val_data.items()}
            )
        if self.test_data is not None:
            metrics["test"] = ModuleDict(
                {k: v.metrics for k, v in self.test_data.items()}
            )
        return metrics

    def train_dataloader(self):
        # Support multiple training datasets - return list of dataloaders
        if not self.train_data:
            raise ValueError("No training data available")

        dataloaders = []
        for dataset_name, dataset in self.train_data.items():
            # Use per-dataset loader config if provided, otherwise fall back to global config
            stage_cfg = self.cfg.data.train[dataset_name]
            loader_cfg = (
                stage_cfg.loader
                if stage_cfg.loader is not None
                else self.cfg.data_loader.train
            )
            if loader_cfg is None:
                raise ValueError(
                    f"No loader config found for training dataset '{dataset_name}' and no global train loader config provided"
                )

            effective_workers = self._effective_num_workers(loader_cfg.num_workers)
            dataloader = DataLoader(
                dataset,
                loader_cfg.batch_size,
                shuffle=True,
                num_workers=effective_workers,
                drop_last=not DEBUG,  # drop last incomplete batch to avoid recompilation
                persistent_workers=(
                    None if effective_workers == 0
                    else loader_cfg.persistent_workers
                ),
                pin_memory=loader_cfg.pin_memory,
                prefetch_factor=loader_cfg.prefetch_factor,
            )
            dataloaders.append(dataloader)

        # If single dataset, return dataloader directly (Lightning expects this)
        if len(dataloaders) == 1:
            return dataloaders[0]

        # Multiple datasets - return list of dataloaders
        return dataloaders

    def get_eval_dataloader(
        self,
        eval_data: dict[str, Evaluation],
        datasets_config: dict[str, StageDataCfg[UncompressedDatasetCfg]],
        loader_config: DataLoaderStageCfg | None = None,
        drop_last: bool = False,
    ) -> list[DataLoader]:
        """
        Helper function to create dataloaders for evaluation data (validation or testing).
        Creates individual dataloaders for each dataset×evaluation combination.
        """
        if not eval_data:
            return []

        dataloaders = []
        for combined_key, evaluation in eval_data.items():
            # Extract dataset name from combined key to get the right loader config
            dataset_name = combined_key.split("/")[0]

            # Get loader config with fallback hierarchy:
            # 1. Per-dataset stage config (val/test)
            # 2. Global stage config (val/test)
            # 3. Global train config
            loader_cfg: DataLoaderStageCfg | None = None

            if (
                dataset_name in datasets_config
                and datasets_config[dataset_name].loader is not None
            ):
                loader_cfg = datasets_config[dataset_name].loader
            elif loader_config is not None:
                loader_cfg = loader_config
            elif self.cfg.data_loader.train is not None:
                loader_cfg = self.cfg.data_loader.train

            if loader_cfg is None:
                raise ValueError(
                    "No loader config found for evaluation dataset")

            effective_workers = self._effective_num_workers(loader_cfg.num_workers)
            dataloader = DataLoader(
                evaluation,
                loader_cfg.batch_size,
                shuffle=False,
                num_workers=effective_workers,
                collate_fn=partial(self.id_collate, id=combined_key),
                persistent_workers=(
                    None if effective_workers == 0
                    else loader_cfg.persistent_workers
                ),
                pin_memory=loader_cfg.pin_memory,
                prefetch_factor=loader_cfg.prefetch_factor,
                drop_last=drop_last,  # drop last incomplete batch to avoid recompilation
            )
            dataloaders.append(dataloader)

        return dataloaders

    def val_dataloader(self):
        if self.val_data is None:
            raise ValueError("No validation data set up yet")
        return self.get_eval_dataloader(
            self.val_data, self.cfg.data.val, self.cfg.data_loader.val, drop_last=False
        )

    def test_dataloader(self):
        if self.test_data is None:
            raise ValueError("No test data set up yet")
        return self.get_eval_dataloader(
            self.test_data, self.cfg.data.test, self.cfg.data_loader.test
        )

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        # Call apply_batch_shim of dataset / evaluation
        if self.trainer is None:
            raise ValueError("Trainer not set yet")
        if self.trainer.training:
            # For training with multiple datasets, use OrderedDict with dataloader_idx
            if not self.train_data:
                raise ValueError("Training data not properly set up")

            # Convert OrderedDict to list to use index-based access
            dataset_names = list(self.train_data.keys())

            if dataloader_idx < len(dataset_names):
                dataset_name = dataset_names[dataloader_idx]
                dataset = self.train_data[dataset_name]
                batch = dataset.apply_batch_shim(batch)
            else:
                raise ValueError(
                    f"Invalid dataloader_idx {dataloader_idx} for training. "
                    f"Available datasets: {len(dataset_names)}"
                )
        # TODO use dataloader_idx instead of id in batch
        elif self.trainer.validating or self.trainer.sanity_checking:
            if self.val_data is None:
                raise ValueError("Val data not set up yet")
            batch["data"] = self.val_data[batch["id"]
                                          ].apply_batch_shim(batch["data"])
        elif self.trainer.testing:
            if self.test_data is None:
                raise ValueError("Test data not set up yet")
            batch["data"] = self.test_data[batch["id"]
                                           ].apply_batch_shim(batch["data"])
        elif self.trainer.predicting:
            raise NotImplementedError("Predicting not implemented yet")
        else:
            raise ValueError(
                "Trainer not in training, validating, testing or predicting"
            )
        return batch
