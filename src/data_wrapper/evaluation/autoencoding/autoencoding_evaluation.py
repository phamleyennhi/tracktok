from abc import ABC
from dataclasses import dataclass
from typing import TypeVar

from src.model_wrapper import AutoencoderModelWrapper
from src.type_extensions import Modality

from ...dataset import Dataset
from ..evaluation import (
    BatchedEvaluationExample,
    Evaluation,
    EvaluationCfg,
    EvaluationOutput,
)


@dataclass
class AutoencodingEvaluationCfg(EvaluationCfg):
    pass


T = TypeVar("T", bound=AutoencodingEvaluationCfg)
B = TypeVar("B", bound=BatchedEvaluationExample)
E = TypeVar("E", bound=EvaluationOutput)


class AutoencodingEvaluation(Evaluation[T, AutoencoderModelWrapper, B, E], ABC):
    def __init__(
        self,
        cfg: T,
        tag: str,
        dataset: Dataset,
        modality: Modality,
        deterministic: bool = False,
    ) -> None:
        super(AutoencodingEvaluation, self).__init__(
            cfg=cfg,
            tag=tag,
            dataset=dataset,
            deterministic=deterministic,
        )
        self.modality: Modality = modality
