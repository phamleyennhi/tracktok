from dataclasses import dataclass

from jaxtyping import Bool, Float
import torch
from torch import nn, Tensor

from .conditioning import Conditioning, ConditioningCfg


@dataclass
class TokenConditioningCfg(ConditioningCfg):
    init_std: float = 0.02


class TokenConditioning(Conditioning[TokenConditioningCfg]):
    """In-context token conditioning with a learned null for classifier-free guidance.

    This is the token-sequence analogue of the class-conditional ``Parameters``
    module (``conditioning/label/parameters.py``): it owns the *null* representation
    and performs the drop -> null substitution, so the denoiser can stay agnostic
    and simply delegate (exactly as ``DiTDenoiser`` delegates to ``class_embedding``).

    The difference from ``Parameters`` is only the form of the condition/null: here
    the condition is a sequence of continuous tokens (e.g. the encoded conditioning
    frames), so the null is a learned token tensor instead of an extra embedding row.
    """

    def __init__(
        self,
        cfg: TokenConditioningCfg,
        num_tokens: int,
        d_cond: int,
    ):
        super(TokenConditioning, self).__init__(cfg)
        self.num_tokens = num_tokens
        self.d_cond = d_cond
        # Learned null condition (the analogue of Parameters' empty-class row).
        self.null = nn.Parameter(torch.zeros(1, num_tokens, d_cond))

    def embed(
        self,
        condition: Float[Tensor, "batch num_tokens d_cond"] | None = None,
        drop_mask: Bool[Tensor, "batch"] | None = None,
    ) -> Float[Tensor, "#batch num_tokens d_cond"]:
        if condition is None:
            # Fully unconditional: return the null for the whole batch.
            assert drop_mask is None
            return self.null
        if drop_mask is not None:
            null = self.null.expand_as(condition)
            condition = torch.where(drop_mask[:, None, None], null, condition)
        return condition

    def init_weights(self) -> None:
        nn.init.normal_(self.null, std=self.cfg.init_std)
