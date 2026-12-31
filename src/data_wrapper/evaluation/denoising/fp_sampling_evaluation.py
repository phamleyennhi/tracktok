from dataclasses import dataclass

from src.model_wrapper import DenoiserModelWrapper
from torch import Tensor

from . import register_evaluation
from .sampling_evaluation import (
    BatchedSamplingExample,
    SamplingEvaluation,
    SamplingEvaluationCfg,
)


@dataclass(kw_only=True)
class FramePredictionSamplingEvaluationCfg(SamplingEvaluationCfg):
    pass


@register_evaluation("fp_sampling", FramePredictionSamplingEvaluationCfg)
class FramePredictionSamplingEvaluation(SamplingEvaluation):
    """Sampling evaluation for frame prediction.

    Identical to :class:`SamplingEvaluation` except the conditioning is the
    encoded first-``num_cond_frames``-frames clip (clean prefix tokens) rather
    than a class label. ``get_zt`` (pure-noise target latent), CFG, decoding and
    FVD against the ground-truth clip are all inherited unchanged.
    """

    def get_conditions(
        self, model: DenoiserModelWrapper, batch: BatchedSamplingExample
    ) -> list[Tensor]:
        cond = model.encode_condition(batch[self.modality])
        return [batch["frame_rate"], cond]
