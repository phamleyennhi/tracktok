from src.registry import Registry
from src.type_extensions import Parameterization

from .flow import Flow, FlowCfg


_flow_registry = Registry(Flow, FlowCfg)


def get_flow(cfg: FlowCfg, parameterization: Parameterization = "ut") -> Flow:
    return _flow_registry.build(cfg, parameterization)


register_flow = _flow_registry.register


from .rectified_flow import RectifiedFlow, RectifiedFlowCfg


__all__ = [
    "Flow",
    "FlowCfg",
    "RectifiedFlow",
    "RectifiedFlowCfg",
    "get_flow",
    "register_flow",
]
