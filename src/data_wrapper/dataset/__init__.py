from src.registry import Registry
from src.type_extensions import ConditioningCfg,  Modality, Split
from .dataset import Dataset, DatasetCfg

_dataset_registry = Registry(Dataset, DatasetCfg)


def get_dataset(
    cfg: DatasetCfg,
    conditioning_cfg: ConditioningCfg,
    modalities: list[Modality],
    split: Split,
    deterministic: bool = False,
) -> Dataset:
    return _dataset_registry.build(
        cfg,
        conditioning_cfg,
        modalities,
        split,
        deterministic,
    )


get_dataset_class = _dataset_registry.get
register_dataset = _dataset_registry.register

from .uncompressed_dataset import UncompressedDataset, UncompressedDatasetCfg  # noqa F401
from .video_dataset import VideoDataset, VideoDatasetCfg  # noqa F401
from .ytvis_dataset import YTVISDataset, YTVISDatasetCfg  # noqa F401
from .evaluation_video_dataset import EvaluationVideoDataset, EvaluationVideoDatasetCfg  # noqa F401

__all__ = [
    "Dataset",
    "DatasetCfg",
    "UncompressedDataset",
    "UncompressedDatasetCfg",
    "VideoDataset",
    "VideoDatasetCfg",
    "YTVISDataset",
    "YTVISDatasetCfg",
    "EvaluationVideoDataset",
    "EvaluationVideoDatasetCfg",
    "get_dataset",
    "get_dataset_class",
    "register_dataset",
]
