from abc import abstractmethod
from dataclasses import dataclass

from src.type_extensions import BatchedExample

from .dataset import B, Dataset, DatasetCfg, T, U


@dataclass(kw_only=True)
class UncompressedDatasetCfg(DatasetCfg):
    """Configuration for uncompressed datasets that need RGB normalization."""

    pass


class UncompressedDataset(Dataset[T, U, B]):
    """Abstract dataset class for uncompressed data with image normalization and scene normalization."""

    @property
    @abstractmethod
    def loaded_resolution(self) -> tuple[int, int]:
        """Get the resolution of loaded data for intrinsics normalization."""
        pass

    def __getitem__(self, index: int) -> U:
        """Get item with intrinsics normalization and image normalization for uncompressed data."""
        sample = super().__getitem__(index)

        # Apply video normalization for uncompressed data
        if "video" in self.modalities:
            if "video" in sample:
                sample["video"] = self.normalize_modality(
                    sample["video"], "video")
            else:
                raise ValueError(
                    "Unexpected input for video modality normalization.")

        return sample

    def apply_batch_shim(self, batch: B) -> BatchedExample:
        """Apply batch shim for uncompressed data."""
        return batch
