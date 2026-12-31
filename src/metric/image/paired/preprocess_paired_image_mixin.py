from typing import NotRequired

from jaxtyping import Bool, Float
from torch import Tensor

from ...preprocess_mixin import Preprocessed, PreprocessMixin


class PreprocessedPairedImage(Preprocessed):
    pred: Float[Tensor, "batch channel height width"]
    target: Float[Tensor, "batch channel height width"]
    pred_mask: NotRequired[Bool[Tensor, "batch"]]


class PreprocessPairedImageMixin(PreprocessMixin[PreprocessedPairedImage]):
    def preprocess(
        self,
        pred: Float[Tensor, "*batch channel height width"],
        target: Float[Tensor, "*batch channel height width"],
        pred_mask: Bool[Tensor, "*batch"] | None = None,
        *args,
        **kwargs
    ) -> PreprocessedPairedImage:
        preprocessed: PreprocessedPairedImage = {
            "pred": pred.flatten(0, -4),
            "target": target.flatten(0, -4),
        }
        if pred_mask is not None:
            preprocessed["pred_mask"] = pred_mask.flatten()
        return preprocessed
