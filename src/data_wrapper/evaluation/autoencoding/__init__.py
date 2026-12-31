from src.registry import Registry
from src.type_extensions import Modality

from ...dataset import Dataset

from .autoencoding_evaluation import AutoencodingEvaluation, AutoencodingEvaluationCfg


_autoencoding_evaluation_registry = Registry(
    AutoencodingEvaluation, AutoencodingEvaluationCfg
)


def get_autoencoding_evaluation(
    cfg: AutoencodingEvaluationCfg,
    tag: str,
    dataset: Dataset,
    modality: Modality,
    deterministic: bool = False,
) -> AutoencodingEvaluation:
    return _autoencoding_evaluation_registry.build(
        cfg, tag, dataset, modality, deterministic
    )


register_autoencoding_evaluation = _autoencoding_evaluation_registry.register

from .reconstruction_evaluation import (
    ReconstructionEvaluation,
    ReconstructionEvaluationCfg,
)  # noqa F401

from .per_token_visualization_evaluation import (
    PerTokenVisualizationEvaluation,
    PerTokenVisualizationEvaluationCfg,
)  # noqa F401


__all__ = [
    "AutoencodingEvaluation",
    "AutoencodingEvaluationCfg",
    "ReconstructionEvaluation",
    "ReconstructionEvaluationCfg",
    "PerTokenVisualizationEvaluation",
    "PerTokenVisualizationEvaluationCfg",
    "get_autoencoding_evaluation",
    "register_autoencoding_evaluation",
]
