from src.registry import Registry
from src.type_extensions import Modality

from ...dataset import Dataset

from .denoising_evaluation import DenoisingEvaluation, DenoisingEvaluationCfg


_denoising_evaluation_registry = Registry(DenoisingEvaluation, DenoisingEvaluationCfg)


def get_denoising_evaluation(
    cfg: DenoisingEvaluationCfg,
    tag: str,
    dataset: Dataset,
    modality: Modality,
    deterministic: bool = False,
) -> DenoisingEvaluation:
    return _denoising_evaluation_registry.build(cfg, tag, dataset, modality, deterministic)


register_evaluation = _denoising_evaluation_registry.register


from .sampling_evaluation import SamplingEvaluation, SamplingEvaluationCfg
from .fp_sampling_evaluation import (
    FramePredictionSamplingEvaluation,
    FramePredictionSamplingEvaluationCfg,
)


__all__ = [
    "DenoisingEvaluation",
    "DenoisingEvaluationCfg",
    "SamplingEvaluation",
    "SamplingEvaluationCfg",
    "FramePredictionSamplingEvaluation",
    "FramePredictionSamplingEvaluationCfg",
    "get_denoising_evaluation",
    "register_evaluation",
]
