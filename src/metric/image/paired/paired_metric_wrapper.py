from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeVar

from jaxtyping import Bool, Float
from torch import Tensor
from torchmetrics.regression import MeanSquaredError as _MSE
from torchmetrics.image import (
    LearnedPerceptualImagePatchSimilarity as _LPIPS,
    PeakSignalNoiseRatio as _PSNR,
    StructuralSimilarityIndexMeasure as _SSIM,
)

from ... import MetricCfg, register_metric
from ...metric_wrapper import MetricWrapper

from .preprocess_paired_image_mixin import (
    PreprocessedPairedImage,
    PreprocessPairedImageMixin,
)


T = TypeVar("T", bound=MetricCfg)


class PairedMetricWrapper(
    PreprocessPairedImageMixin, MetricWrapper[T, PreprocessedPairedImage]
):
    def _update(self, p: PreprocessedPairedImage) -> None:
        pred = p["pred"]
        target = p["target"]
        if "pred_mask" in p:
            pred = pred[p["pred_mask"]]
            target = target[p["pred_mask"]]
        if pred.size(0) > 0:
            if self._requires_contiguous:
                pred = pred.contiguous()
                target = target.contiguous()
            self._wrapped.update(pred, target)


@dataclass
class MSECfg(MetricCfg):
    squared: bool = True


@register_metric("mse", MSECfg)
class MSE(PairedMetricWrapper[MSECfg]):
    _wrapped_class = _MSE
    _constants = {"num_outputs": 1}
    _requires_contiguous = True


@dataclass
class LPIPSCfg(MetricCfg):
    net_type: Literal["vgg", "alex", "squeeze"] = "alex"
    reduction: Literal["sum", "mean"] = "mean"


@register_metric("lpips", LPIPSCfg)
class LPIPS(PairedMetricWrapper[LPIPSCfg]):
    _wrapped_class = _LPIPS
    _constants = {"normalize": True}


@dataclass
class PSNRCfg(MetricCfg):
    base: float = 10.0
    reduction: Literal["elementwise_mean", "sum", "none", None] = "elementwise_mean"
    dim: int | tuple[int, ...] | None = None
    # Report the mean over samples of the per-sample PSNR (-10*log10(mse_i))
    # rather than a single -10*log10 over the globally pooled MSE. For video a
    # "sample" is a whole clip (all frames pooled), matching LARP's
    # `rfvd_evaluator` (`psnr_given_mse`, with MSE taken per clip over dims
    # (1,2,3,4)). The two aggregations differ by Jensen's inequality --
    # per-sample reads systematically higher. This is the default so PSNR is
    # directly comparable to LARP's tokenizer numbers; set per_sample=False to
    # recover the old pooled PSNR. NOTE: the two coincide at batch_size 1 (one
    # clip per batch) and diverge only once a batch holds more than one clip.
    per_sample: bool = True


@register_metric("psnr", PSNRCfg)
class PSNR(PairedMetricWrapper[PSNRCfg]):
    _wrapped_class = _PSNR
    _constants = {"data_range": 1.0}

    def __init__(self, cfg: PSNRCfg) -> None:
        super().__init__(cfg)
        self._per_sample = cfg.per_sample

    def _wrapped_kwargs(self, cfg: PSNRCfg) -> dict:
        # `per_sample` is a wrapper-level switch, not a PeakSignalNoiseRatio arg.
        # When set, score one PSNR per sample then average: preprocess() keeps
        # dim 0 as the sample, so (1, 2, 3) reduces over "everything else".
        kwargs = {**self._constants, "base": cfg.base}
        if cfg.per_sample:
            kwargs.update(dim=(1, 2, 3), reduction="elementwise_mean")
        else:
            kwargs.update(dim=cfg.dim, reduction=cfg.reduction)
        return kwargs

    def preprocess(
        self,
        pred: Float[Tensor, "*batch channel height width"],
        target: Float[Tensor, "*batch channel height width"],
        pred_mask: Bool[Tensor, "*batch"] | None = None,
        *args,
        **kwargs,
    ) -> PreprocessedPairedImage:
        if not self._per_sample:
            return super().preprocess(pred, target, pred_mask, *args, **kwargs)
        # Keep dim 0 as the sample (a clip for video); fold the frame axis into
        # the channels so the wrapped PSNR's dim=(1, 2, 3) pools each clip into
        # one MSE before the log -- i.e. one PSNR per clip, then mean over clips.
        preprocessed: PreprocessedPairedImage = {
            "pred": pred.flatten(1, -3),
            "target": target.flatten(1, -3),
        }
        if pred_mask is not None:
            preprocessed["pred_mask"] = pred_mask.flatten()
        return preprocessed


@dataclass
class SSIMCfg(MetricCfg):
    gaussian_kernel: bool = True
    sigma: float | Sequence[float] = 1.5
    kernel_size: int | Sequence[int] = 11
    reduction: Literal["elementwise_mean", "sum", "none", None] = "elementwise_mean"
    k1: float = 0.01
    k2: float = 0.03
    return_full_image: bool = False
    return_contrast_sensitivity: bool = False


@register_metric("ssim", SSIMCfg)
class SSIM(PairedMetricWrapper[SSIMCfg]):
    _wrapped_class = _SSIM
    _constants = {"data_range": 1.0}
