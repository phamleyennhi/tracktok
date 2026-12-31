from src.registry import Registry

from .metric import Metric, MetricCfg


_metric_registry = Registry(Metric, MetricCfg)


def get_metric(cfg: MetricCfg) -> Metric:
    return _metric_registry.build(cfg)


register_metric = _metric_registry.register

# Import after the registry is initialized so the metric decorators run.
from .image.paired import paired_metric_wrapper  # noqa: F401
from .video import fvd_metric_wrapper  # noqa: F401
