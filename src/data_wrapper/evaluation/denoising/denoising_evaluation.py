from abc import ABC
from dataclasses import dataclass
from typing import TypeVar

from src.model_wrapper import DenoiserModelWrapper
from src.type_extensions import Modality

from ..evaluation import (
    BatchedEvaluationExample,
    Evaluation,
    EvaluationCfg,
    EvaluationOutput,
)

from ...dataset import Dataset


@dataclass
class DenoisingEvaluationCfg(EvaluationCfg):
    pass


T = TypeVar("T", bound=DenoisingEvaluationCfg)
B = TypeVar("B", bound=BatchedEvaluationExample)
E = TypeVar("E", bound=EvaluationOutput)


class DenoisingEvaluation(Evaluation[T, DenoiserModelWrapper, B, E], ABC):
    def __init__(
        self,
        cfg: T,
        tag: str,
        dataset: Dataset,
        modality: Modality,
        deterministic: bool = False,
    ) -> None:
        super(DenoisingEvaluation, self).__init__(
            cfg=cfg,
            tag=tag,
            dataset=dataset,
            deterministic=deterministic,
        )
        self.modality: Modality = modality
