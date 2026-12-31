from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial

import torch

from jaxtyping import Float

from src.misc.tensor import unsqueeze_multi_dims
from src.model_wrapper.denoiser_model_wrapper import DenoiserModelWrapper
from src.type_extensions import SamplingStepOutput
from torch import Tensor


from . import register_sampler, Sampler, SamplerCfg


@dataclass
class FixedSamplerCfg(SamplerCfg):
    num_steps: int


@register_sampler("fixed", FixedSamplerCfg)
class FixedSampler(Sampler[FixedSamplerCfg]):

    @property
    def num_noise_level_values(self) -> int | None:
        return self.cfg.num_steps + 1

    @torch.no_grad()
    def sample(
        self,
        model: DenoiserModelWrapper,
        z_t: Float[Tensor, "batch *shape"],
        t: Float[Tensor, "batch"],
        *conditions,
        # token: Float[Tensor, "batch token d_token"] | None = None,
        # token_mask: Bool[Tensor, "batch token"] | None = None,
        return_intermediate: bool = False,
        return_time: bool = False,
        return_x: bool = False,
        return_zt: bool = True,
    ) -> Iterator[SamplingStepOutput]:
        get_sampling_output = partial(
            self.get_sampling_step_output,
            model=model,
            return_time=return_time,
            return_x=return_x,
            return_zt=return_zt,
        )
        # Equal-sized steps
        all_t: Tensor = torch.linspace(
            1, 0, self.cfg.num_steps + 1, device=model.device
        )
        # Make zero-sized steps for everything starting lower
        all_t = torch.minimum(unsqueeze_multi_dims(all_t, t.ndim), t)

        t_next = all_t[0]
        next_state = None
        for i, t in enumerate(all_t[:-1]):
            t_next = all_t[i + 1]
            next_state = self.sampling_step(
                model, z_t, t, t_next, *conditions, return_x=return_x
            )

            if return_intermediate:
                yield get_sampling_output(
                    step=i,
                    z_t=z_t,
                    t=t,
                    x=next_state.get("x", None),
                    is_last_step=False,
                )

            z_t = next_state["z_t"]

        yield get_sampling_output(
            step=self.cfg.num_steps,
            z_t=z_t,
            t=t_next,
            x=(
                next_state.get("x", None)
                if next_state is not None
                else z_t if return_x else None
            ),
            is_last_step=True,
        )
