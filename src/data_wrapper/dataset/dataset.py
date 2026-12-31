import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, NotRequired, TypedDict, TypeVar

from src.type_extensions import BatchedExample, ConditioningCfg, Modality, Split

from jaxtyping import Float, Int64
from torch import Tensor
from torch.utils.data import Dataset as TorchDataset


@dataclass(kw_only=True)
class DatasetCfg:
    root: Path
    frame_step_size: int = 1
    subset: int | list[int] | str | None = None
    modalities: list[Modality] | None = None
    zero_centered_rgb: bool = True


class UnbatchedDataExample(TypedDict):
    scene_name: str
    index: int
    frame_rate: float
    video: Float[Tensor, "view frame channel height width"]
    text: NotRequired[str]


class BatchedDataExample(TypedDict):
    scene_name: list[str]
    index: Int64[Tensor, "batch"]
    frame_rate: Float[Tensor, "batch"]
    video: Float[Tensor, "batch view frame channel height width"]
    text: NotRequired[list[str]]


T = TypeVar("T", bound=DatasetCfg)
U = TypeVar("U", bound=UnbatchedDataExample)
B = TypeVar("B", bound=BatchedDataExample)


class Dataset(TorchDataset, Generic[T, U, B], ABC):
    """Base dataset class with common functionality for all dataset types."""

    cfg: T
    conditioning_cfg: ConditioningCfg
    split: Split

    def __init__(
        self,
        cfg: T,
        conditioning_cfg: ConditioningCfg,
        modalities: list[Modality],
        split: Split,
        deterministic: bool = False,
    ) -> None:
        if cfg.modalities is not None:
            # Validate that dataset modalities are a subset of model modalities
            dataset_modalities_set = set(cfg.modalities)
            model_modalities_set = set(modalities)
            if not dataset_modalities_set.issubset(model_modalities_set):
                raise ValueError(
                    f"Dataset modalities {cfg.modalities} must be a subset of model modalities {modalities}"
                )
            effective_modalities = cfg.modalities
        else:
            effective_modalities = modalities
        assert len(effective_modalities) >= 1, "Cannot load no modality"

        super().__init__()
        self.cfg = cfg
        self.conditioning_cfg = conditioning_cfg
        self.modalities = effective_modalities
        self.split = split
        self.deterministic = deterministic

        self.indices, self.subset_size = self.get_subset(
            cfg.subset, self.data_size
        )

    @staticmethod
    def get_modality_channels(
        cfg: T, modalities: list[Modality]
    ) -> dict[Modality, int]:
        d_data = {}
        for modality in modalities:
            if modality == "video":
                d_data[modality] = 3
            else:
                raise ValueError(f"Unknown modality {modality}")
        return d_data

    def normalize_modality(
        self, input_tensor: Float[Tensor, "*batch channel height width"], modality: Modality
    ) -> Float[Tensor, "*batch channel height width"]:
        """Normalize modality data (e.g., RGB normalization for images)."""
        if modality == "video":
            return 2 * input_tensor - 1 if self.cfg.zero_centered_rgb else input_tensor
        else:
            raise ValueError(f"Unknown modality {modality}")

    def denormalize_modality(
        self, input_tensor: Float[Tensor, "*batch channel height width"], modality: Modality
    ) -> Float[Tensor, "*batch channel height width"]:
        """Denormalize modality data."""
        if modality == "video":
            return (input_tensor + 1) / 2 if self.cfg.zero_centered_rgb else input_tensor
        else:
            raise ValueError(f"Unknown modality {modality}")

    @staticmethod
    def get_subset(
        subset: int | list[int] | str | None, split_size: int
    ) -> tuple[list[int] | None, int | None]:
        indices = None
        subset_size = None
        if isinstance(subset, str):
            assert os.path.isfile(subset) and subset.lower().endswith(
                ".json"
            ), "If subset is a string, it is expected to the path to a json file"
            with open(subset, "r") as f:
                indices = json.load(f)
            subset_size = len(indices)
        elif isinstance(subset, int):
            subset_size = subset
        elif isinstance(subset, list):
            indices = list(range(subset[0], min(subset[1], split_size)))
            subset_size = len(indices)
        return indices, subset_size

    @abstractmethod
    def load(self, index: int) -> dict:
        pass

    def __getitem__(self, index: int) -> U:
        """Base __getitem__ with minimal processing."""
        sample = self.load(
            index if self.indices is None else self.indices[index])
        sample["index"] = index

        if self.conditioning_cfg.text and "text" not in sample:
            raise ValueError(
                "Text not loaded even though expected text conditioning")

        return sample  # type: ignore

    @abstractmethod
    def apply_batch_shim(self, batch: B) -> BatchedExample:
        pass

    @property
    @abstractmethod
    def data_size(self) -> int:
        """
        Returns the size of the dataset split (train/val/test).
        """
        pass

    def __len__(self) -> int:
        if self.subset_size is not None:
            num_elem = self.subset_size
        else:
            num_elem = self.data_size  # dataset split size
        return num_elem
