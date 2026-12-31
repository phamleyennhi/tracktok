from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from jaxtyping import Float, Int64
from torch import Tensor


VideoPreprocessingFPS: float = 10.0
FullPrecision = Literal[32, 64, "32-true", "64-true", "32", "64"]
HalfPrecision = Literal[
    16, "16-true", "16-mixed", "bf16-true", "bf16-mixed", "bf16", "16"
]
Modality = Literal["video"]
Parameterization = Literal["eps", "ut"]
Split = Literal["train", "val", "test", "all"]


MODALITIES: tuple[Modality, ...] = ("video",)


# NOTE conditioning both required for model and dataset
# therefore define here to avoid circular dependencies
@dataclass
class ConditioningCfg:
    text: bool = False


# NOTE torch configuration shared between runner and model wrappers
# therefore define here to avoid circular dependencies
@dataclass
class TorchCfg:
    float32_matmul_precision: Literal["highest",
                                      "high", "medium"] | None = None
    cudnn_benchmark: bool = False


# TODO remove this probably!
class UnbatchedExample(TypedDict):
    scene_name: str
    index: int
    frame_rate: float  # TODO
    video: NotRequired[Float[Tensor, "frame _ height width"]]
    text: NotRequired[str]


class BatchedExample(TypedDict):
    scene_name: list[str]
    index: Int64[Tensor, "batch"]
    frame_rate: Float[Tensor, "batch"]  # TODO
    video: NotRequired[Float[Tensor, "batch frame _ height width"]]
    action: NotRequired[list[str]]
    text: NotRequired[list[str]]


# TODO mapping from batches to datasets could also be achieved via dataloader_idx
class BatchedEvaluationExample(TypedDict):
    id: str
    data: dict


# TODO possibly extend this to replace src.misc.diagonal_gaussian
# but in a torch.compile friendly way
@dataclass(frozen=True)
class DiagonalGaussian:
    mean: Float[Tensor, "*batch n_token d_latent"]
    logvar: Float[Tensor,
                  "*batch n_token d_latent"] | None = None


# TODO make dataclasses out of all these

LatentData = Float[Tensor,
                   "batch modality d_latent t_latent h_latent w_latent"]


class Sample(TypedDict):
    z_t: LatentData
    t: NotRequired[Float[Tensor, "batch modality"]]
    x: NotRequired[LatentData]


Scene = Float[Tensor, "batch frame channel height width"]


class SamplingStepOutput(TypedDict):
    # NOTE these are after application of denoiser_model_wrapper.decode
    z_t: NotRequired[Scene]
    t: NotRequired[Float[Tensor, "batch"]]
    x: NotRequired[Scene]
    step: int
    is_last_step: bool
