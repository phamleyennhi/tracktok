from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypedDict, TypeVar, Union

from jaxtyping import Float
from torch import Tensor
from torchmetrics import Metric as TorchmetricsMetric


@dataclass
class MetricCfg:
    pass


class Preprocessed(TypedDict):
    pass


T = TypeVar("T", bound=MetricCfg)
P = TypeVar("P", bound=Preprocessed)


class Metric(TorchmetricsMetric, ABC, Generic[T, P]):
    # NOTE assumes images to be in data range [0, 1]

    def __init__(self, cfg: T) -> None:
        super().__init__()
        self.cfg = cfg

    @abstractmethod
    def preprocess(self, *args, **kwargs) -> P:
        pass

    def update(self, *args, **kwargs) -> None:
        self._update(self.preprocess(*args, **kwargs))

    @abstractmethod
    def _update(self, p: P) -> None:
        pass

    @abstractmethod
    def compute(self) -> Union[Float[Tensor, ""], dict[str, Float[Tensor, ""]]]:
        pass
