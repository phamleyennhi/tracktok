import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic, NotRequired, TypedDict, TypeVar

import hydra

from jaxtyping import Float
from src.metric import get_metric, MetricCfg
from src.model_wrapper import ModelWrapper
from src.type_extensions import Split
from torch import Tensor
from torch.utils.data import Dataset as TorchDataset, Subset
from torchmetrics import MetricCollection

from ..dataset import Dataset


@dataclass
class EvaluationCfg:
    # Default: full dataset
    num_samples: int | None = None
    dataset_indices: tuple[int, int] | None = None
    # Optional override for the dataset split used during evaluation.
    # This is useful when a benchmark protocol requires comparing against the
    # training distribution rather than the default validation/test split.
    dataset_split: Split | None = None
    metrics: dict[str, MetricCfg] = field(default_factory=dict)
    # Random seed for deterministic sample selection.
    # Ensures the same subset of samples is chosen across different runs
    # (e.g. comparing different model checkpoints on the exact same videos).
    seed: int = 42


class BatchedEvaluationExample(TypedDict):
    name: list[str]


class EvaluationOutput(TypedDict):
    key: str
    names: list[str]
    metrics: NotRequired[dict[str, Float[Tensor, ""]]]


T = TypeVar("T", bound=EvaluationCfg)
M = TypeVar("M", bound=ModelWrapper)
B = TypeVar("B", bound=BatchedEvaluationExample)
E = TypeVar("E", bound=EvaluationOutput)


class Evaluation(TorchDataset, Generic[T, M, B, E], ABC):
    def __init__(
        self, cfg: T, tag: str, dataset: Dataset, deterministic: bool = False
    ) -> None:
        super(Evaluation, self).__init__()
        self.cfg = cfg
        self.tag = tag
        self.dataset = dataset
        if self.cfg.dataset_indices is not None:
            self.subset = Subset(self.dataset, range(*self.cfg.dataset_indices))
        else:
            self.subset = self.dataset
        if self.cfg.num_samples is not None and self.cfg.num_samples > len(self.subset):
            raise ValueError(
                f"num_samples {self.cfg.num_samples} > len(self.subset) {len(self.subset)}"
            )

        self.deterministic = deterministic
        # Initialize random number generator for deterministic behavior
        self._rng = random.Random()
        self._epoch_seed = self.cfg.seed

        # Track access pattern to detect epoch transitions
        self._access_count = 0

        # Initialize current subset indices
        self.current_subset_indices = None
        self.resample_subset(epoch=self.cfg.seed)

        # TODO do we really want to have metrics in base Evaluation class?
        self.metrics = MetricCollection(
            {k: get_metric(v) for k, v in cfg.metrics.items()}, compute_groups=False
        )

    @property
    def output_path(self) -> Path:
        return Path(hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"])

    @abstractmethod
    def validate(self, model: M, batch: B, batch_idx: int) -> None:
        pass

    @abstractmethod
    def test(self, model: M, batch: B, batch_idx: int) -> None:
        pass

    def predict(self, model: M, batch: B, batch_idx: int) -> None:
        raise NotImplementedError()

    def _get_subset_item(self, idx: int):
        """
        Automatically detects epoch transitions by counting accesses.
        When we've seen all indices and then access index 0 again, it's a new epoch.
        """
        # Detect new epoch: index 0 accessed after completing a full cycle
        if idx == 0 and self._access_count >= len(self):
            self.resample_subset()
            self._access_count = 0

        self._access_count += 1

        if self.current_subset_indices is not None:
            actual_idx = self.current_subset_indices[idx]
            return self.subset[actual_idx]
        return self.subset[idx]

    def __getitem__(self, idx: int):
        return self._get_subset_item(idx)

    def apply_batch_shim(self, batch) -> B:
        return self.dataset.apply_batch_shim(batch)

    def resample_subset(self, epoch: int | None = None) -> None:
        """
        Create a new random subset of the wrapped self.subset dataset.

        Args:
            epoch: Optional epoch number for deterministic seeding. If None, uses internal counter.
        """
        # Update epoch seed for deterministic behavior
        if epoch is not None:
            self._epoch_seed = epoch
        else:
            self._epoch_seed += 1

        # Set seed for deterministic behavior
        if self.deterministic:
            self._rng.seed(self._epoch_seed)

        # Determine how many samples to use
        subset_size = len(self.subset)
        if self.cfg.num_samples is not None:
            num_samples = min(self.cfg.num_samples, subset_size)
        else:
            num_samples = subset_size

        # Generate new random subset indices
        if num_samples == subset_size:
            # Use all available indices (just shuffle them for randomness)
            self.current_subset_indices = list(range(subset_size))
            if self.deterministic:
                self._rng.shuffle(self.current_subset_indices)
            else:
                random.shuffle(self.current_subset_indices)
        else:
            # Sample random subset
            if self.deterministic:
                self.current_subset_indices = self._rng.sample(
                    range(subset_size), num_samples
                )
            else:
                self.current_subset_indices = random.sample(
                    range(subset_size), num_samples
                )

    def __len__(self) -> int:
        if self.cfg.num_samples is None:
            return len(self.subset)
        return self.cfg.num_samples

    def log_metrics(
        self,
        model: M,
        eval_output: E,
        batch_size: int | None = None,
        on_step: bool = False,
        on_epoch: bool = True,
        sync_dist: bool = True,
    ) -> None:
        if "metrics" in eval_output:
            # NOTE uses pytorch lightning magic, i.e., mean-reduction metric
            # accumulation and logging at epoch level
            model.log_dict(
                # prepend metric keys for logging purposes
                {
                    f"{eval_output['key']}/{k}": v
                    for k, v in eval_output["metrics"].items()
                },
                add_dataloader_idx=False,
                batch_size=batch_size,
                on_step=on_step,
                on_epoch=on_epoch,
                sync_dist=sync_dist,
            )

    def on_epoch_end(self, model: M) -> None:
        """Optional hook for end-of-epoch evaluation logging."""
        return None
