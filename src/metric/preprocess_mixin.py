from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from .metric import Preprocessed


P = TypeVar("P", bound=Preprocessed)


class PreprocessMixin(ABC, Generic[P]):
    @abstractmethod
    def preprocess(self, *args, **kwargs) -> P:
        pass
