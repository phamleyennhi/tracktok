from src.registry import Registry
from src.model_wrapper.denoiser.conditioning.label.label_conditioning import LabelConditioning, LabelConditioningCfg


_label_conditioning_registry = Registry(LabelConditioning, LabelConditioningCfg)


def get_label_conditioning(
    label_conditioning_cfg: LabelConditioningCfg,
    d_out: int,
    num_labels: int
) -> LabelConditioning:
    return _label_conditioning_registry.build(label_conditioning_cfg, d_out, num_labels)


register_label_conditioning = _label_conditioning_registry.register


from src.model_wrapper.denoiser.conditioning.label.parameters import Parameters, ParametersCfg


__all__ = [
    "LabelConditioning", "LabelConditioningCfg",
    "Parameters", "ParametersCfg",
    "get_label_conditioning",
    "register_label_conditioning"
]
