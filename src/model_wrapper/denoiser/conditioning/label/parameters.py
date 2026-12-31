from dataclasses import dataclass

from jaxtyping import Bool, Float, Int64
import torch
from torch import nn, Tensor

from . import LabelConditioning, LabelConditioningCfg, register_label_conditioning


@dataclass
class ParametersCfg(LabelConditioningCfg):
    init_std: float = 0.02


@register_label_conditioning("parameters", ParametersCfg)
class Parameters(LabelConditioning[ParametersCfg]):
    def __init__(
        self,
        cfg: ParametersCfg,
        d_out: int,
        num_labels: int
    ):
        super(Parameters, self).__init__(cfg, d_out, num_labels)
        self.emb = nn.Embedding(num_labels+1, d_out)   # +1 for empty class

    def embed(
        self,
        label: Int64[Tensor, "batch"] | None,
        drop_mask: Bool[Tensor, "batch"] | None = None
    ) -> Float[Tensor, "batch d_out"]:
        if label is None:
            assert drop_mask is None
            label = torch.full((1,), fill_value=self.num_labels, dtype=torch.long, device=self.emb.weight.device)
        elif drop_mask is not None:
            label = torch.where(drop_mask, self.num_labels, label)   # empty class with class ID n_classes
        return self.emb(label)

    def init_weights(self) -> None:
        nn.init.normal_(self.emb.weight, std=self.cfg.init_std)
