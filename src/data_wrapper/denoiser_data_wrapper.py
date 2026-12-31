from dataclasses import dataclass

from src.type_extensions import Modality

from .data_wrapper import DataWrapper, DataWrapperCfg

from .dataset import Dataset
from .evaluation.denoising import (
    DenoisingEvaluation,
    DenoisingEvaluationCfg,
    get_denoising_evaluation,
)


@dataclass
class DenoiserDataWrapperCfg(DataWrapperCfg[DenoisingEvaluationCfg]):
    pass


class DenoiserDataWrapper(DataWrapper[DenoiserDataWrapperCfg, DenoisingEvaluationCfg]):

    @property
    def modality(self) -> Modality:
        return self.modalities[0] # only video modality is supported for now

    def get_evaluation(
        self,
        cfg: DenoisingEvaluationCfg,
        tag: str,
        dataset: Dataset,
        deterministic: bool = False,
    ) -> DenoisingEvaluation:
        return get_denoising_evaluation(cfg, tag, dataset, self.modality, deterministic)
