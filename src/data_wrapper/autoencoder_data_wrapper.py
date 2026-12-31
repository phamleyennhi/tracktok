from dataclasses import dataclass

from src.misc.step_tracker import StepTracker
from src.type_extensions import ConditioningCfg, Modality

from .data_wrapper import DataWrapper, DataWrapperCfg
from .dataset import Dataset
from .evaluation.autoencoding import (
    AutoencodingEvaluation,
    AutoencodingEvaluationCfg,
    get_autoencoding_evaluation,
)


@dataclass
class AutoencoderDataWrapperCfg(DataWrapperCfg[AutoencodingEvaluationCfg]):
    pass


class AutoencoderDataWrapper(
    DataWrapper[AutoencoderDataWrapperCfg, AutoencodingEvaluationCfg]
):
    def __init__(
        self,
        cfg: AutoencoderDataWrapperCfg,
        conditioning: ConditioningCfg,
        modalities: list[Modality],
        step_tracker: StepTracker | None = None,
    ) -> None:
        if len(modalities) != 1:
            raise ValueError(
                f"Expected exactly one modality but got {modalities}")
        super().__init__(cfg, conditioning, modalities, step_tracker)

    @property
    def modality(self) -> Modality:
        return self.modalities[0]

    def get_evaluation(
        self,
        cfg: AutoencodingEvaluationCfg,
        tag: str,
        dataset: Dataset,
        deterministic: bool = False,
    ) -> AutoencodingEvaluation:
        return get_autoencoding_evaluation(
            cfg, tag, dataset, self.modality, deterministic
        )
