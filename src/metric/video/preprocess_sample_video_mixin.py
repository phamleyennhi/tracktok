from typing import NotRequired

from jaxtyping import Bool, Float
from torch import Tensor

from ..preprocess_mixin import Preprocessed, PreprocessMixin


class PreprocessedSampleVideo(Preprocessed):
    pred: Float[Tensor, "batch frame channel height width"]
    target: Float[Tensor, "batch frame channel height width"]
    pred_mask: NotRequired[Bool[Tensor, "batch"]]


class PreprocessSampleVideoMixin(PreprocessMixin[PreprocessedSampleVideo]):
    def preprocess(
        self,
        pred: Float[Tensor, "batch frame channel height width"] | None = None,
        target: Float[Tensor, "batch frame channel height width"] | None = None,
        pred_mask: Bool[Tensor, "batch"] | None = None,
        *args,
        **kwargs,
    ) -> PreprocessedSampleVideo:
        preprocessed: PreprocessedSampleVideo = {}
        if pred is not None:
            preprocessed["pred"] = pred
        if target is not None:
            preprocessed["target"] = target
        if pred_mask is not None:
            preprocessed["pred_mask"] = pred_mask
        return preprocessed
