from abc import ABC
from typing import Any, TypeVar

from torchmetrics import Metric as TorchmetricsMetric

from . import Metric, MetricCfg
from .metric import Preprocessed


T = TypeVar("T", bound=MetricCfg)
P = TypeVar("P", bound=Preprocessed)


class MetricWrapper(Metric[T, P], ABC):
    _wrapped_class: type[TorchmetricsMetric]
    _constants: dict[str, Any] = {}
    _requires_contiguous: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Copy torchmetrics flags from the wrapped class to this wrapper class."""
        super().__init_subclass__(**kwargs)

        # Only copy flags if we have a wrapped class defined
        if hasattr(cls, "_wrapped_class") and cls._wrapped_class is not None:
            wrapped_class = cls._wrapped_class

            # Copy the three main torchmetrics flags if they exist on the wrapped class
            if hasattr(wrapped_class, "is_differentiable") and not hasattr(
                cls, "is_differentiable"
            ):
                cls.is_differentiable = wrapped_class.is_differentiable

            if hasattr(wrapped_class, "higher_is_better") and not hasattr(
                cls, "higher_is_better"
            ):
                cls.higher_is_better = wrapped_class.higher_is_better

            if hasattr(wrapped_class, "full_state_update") and not hasattr(
                cls, "full_state_update"
            ):
                cls.full_state_update = wrapped_class.full_state_update

            # Optional: Copy plot bounds and legend name if they exist
            if hasattr(wrapped_class, "plot_lower_bound") and not hasattr(
                cls, "plot_lower_bound"
            ):
                cls.plot_lower_bound = wrapped_class.plot_lower_bound

            if hasattr(wrapped_class, "plot_upper_bound") and not hasattr(
                cls, "plot_upper_bound"
            ):
                cls.plot_upper_bound = wrapped_class.plot_upper_bound

            if hasattr(wrapped_class, "plot_legend_name") and not hasattr(
                cls, "plot_legend_name"
            ):
                cls.plot_legend_name = wrapped_class.plot_legend_name

    def __init__(self, cfg: T) -> None:
        super().__init__(cfg)
        self._wrapped = self._wrapped_class(**self._wrapped_kwargs(cfg))

    def _wrapped_kwargs(self, cfg: T) -> dict[str, Any]:
        """Kwargs forwarded to the wrapped torchmetrics class.

        Defaults to every cfg field plus the wrapper's constants. Subclasses
        override this when a cfg field is a wrapper-level switch that the
        torchmetrics class does not accept (e.g. PSNR's `per_sample`).
        """
        return {**cfg.__dict__, **self._constants}

    def compute(self) -> Any:
        return self._wrapped.compute()
