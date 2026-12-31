from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Generic, Literal, TypeVar

import torch

from jaxtyping import Bool, Float, Shaped

from src.misc.tensor import unsqueeze_as
from src.model_wrapper import DenoiserModelWrapper

from src.type_extensions import Sample, SamplingStepOutput
from torch import Tensor


@dataclass
class CFGSchedulerCfg:
    """Apply constant classifier-free guidance from t_start through t=0."""

    name: Literal["constant"] = "constant"
    scale: float | int = 1.0
    t_start: float | int = 1

    def __call__(self, t: Tensor) -> Tensor:
        return torch.where(t <= self.t_start, self.scale, 1)


@dataclass(kw_only=True)
class SamplerCfg:
    alpha: float | int = 0
    temperature: float | int = 1
    use_ema: bool = True  # NOTE ignored if model does not have EMA
    label_cfg_scheduler: CFGSchedulerCfg = field(default_factory=CFGSchedulerCfg)
    # hyperparameter for the number of channels considered for CFG
    # NOTE this can be used for reproducing original DiT results with bug
    num_cfg_channels: int | None = None


T = TypeVar("T", bound=SamplerCfg)


class Sampler(Generic[T], ABC):
    def __init__(
        self,
        cfg: T,
    ) -> None:
        super(Sampler, self).__init__()
        self.cfg = cfg
        self.label_cfg_scheduler = cfg.label_cfg_scheduler

    @property
    @abstractmethod
    def num_noise_level_values(self) -> int | None:
        pass

    @staticmethod
    def prepare_classifier_free_guidance_split(
        batch_size: int,
        device: torch.device,
        *args: Shaped[Tensor, "batch *_"],
        num_conditions: int = 1,
    ) -> tuple[
        Bool[Tensor, "condition condition_plus_one_times_batch"],
        tuple[Shaped[Tensor, "condition_plus_one_times_batch *_"], ...],
    ]:
        drop_mask = torch.eye(
            num_conditions, num_conditions + 1, dtype=torch.bool, device=device
        )
        drop_mask = drop_mask.repeat_interleave(batch_size, dim=1)

        res = tuple(
            (arg.repeat(num_conditions + 1, *((arg.ndim - 1) * (1,)))) for arg in args
        )
        return drop_mask, res

    def merge_classifier_free_guidance(
        self,
        cfg_scale: Float[Tensor, "condition batch *_"],
        mean_theta: Float[Tensor, "condition_plus_one_times_batch *_"],
        v_theta: Float[Tensor, "condition_plus_one_times_batch *_"] | None,
        *args: Shaped[Tensor, "condition_plus_one_times_batch ..."],
        dim: int,
    ) -> tuple[
        tuple[
            Float[Tensor, "batch *_"],  # mean_theta
            Float[Tensor, "batch *_"] | None,  # v_theta
        ],
        tuple[Shaped[Tensor, "batch *_"], ...],
    ]:
        num_conditions, batch_size = cfg_scale.shape[:2]
        uncond_mean, cond_mean = mean_theta[:-batch_size], mean_theta[-batch_size:]
        uncond_mean = uncond_mean.unflatten(dim=0, sizes=(num_conditions, batch_size))

        # [C, B] -> [C, B, 1, ..., 1], broadcastable to uncond/cond predictions.
        cfg_scale = cfg_scale.view(
            *cfg_scale.shape, *([1] * (uncond_mean.ndim - cfg_scale.ndim))
        ).to(dtype=cond_mean.dtype, device=cond_mean.device)

        if self.cfg.num_cfg_channels is not None:
            channel_size = cond_mean.shape[dim]
            if self.cfg.num_cfg_channels < 0 or self.cfg.num_cfg_channels > channel_size:
                raise ValueError(
                    f"num_cfg_channels must be in [0, {channel_size}], got {self.cfg.num_cfg_channels}"
                )

            mask_shape = [1] * cond_mean.ndim
            mask_shape[dim] = channel_size # [1, 1, D]
            channel_mask = torch.zeros(
                mask_shape, dtype=cond_mean.dtype, device=cond_mean.device
            )
            channel_mask.narrow(dim, 0, self.cfg.num_cfg_channels).fill_(1)
            mean_cfg_scale = 1 + (cfg_scale - 1) * channel_mask.unsqueeze(0)
        else:
            mean_cfg_scale = cfg_scale

        # ((w1 + w2 + ...) + (1 - num_conditions)) * cond - (w1 - 1) * uncond1 - (w2 - 1) * uncond2 - ...
        mean_theta = (mean_cfg_scale.sum(0) + (1 - num_conditions)) * cond_mean - (
            (mean_cfg_scale - 1) * uncond_mean
        ).sum(0)

        if v_theta is not None:
            # NOTE this is not clear what to do here!
            # Take variance of conditional output to match other works with single condition
            v_theta = v_theta[-batch_size:]

        res = tuple(arg[:batch_size] for arg in args)
        return (mean_theta, v_theta), res

    @staticmethod
    def get_sampling_step_output(
        model: DenoiserModelWrapper,
        step: int,
        z_t: Float[Tensor, "batch *shape"],
        t: Float[Tensor, "batch"] | None = None,
        x: Float[Tensor, "batch *shape"] | None = None,
        is_last_step: bool = False,
        return_time: bool = False,
        return_x: bool = False,
        return_zt: bool = True,
    ) -> SamplingStepOutput:
        out = SamplingStepOutput(step=step, is_last_step=is_last_step)
        if return_time:
            raise NotImplementedError("return_time not implemented")
        if return_x:
            assert x is not None
            out["x"] = model.decode(x)
        if return_zt or is_last_step:
            # always return z_t for the last step
            out["z_t"] = model.decode(z_t)
        return out

    def sampling_step(
        self,
        model: DenoiserModelWrapper,
        z_t: Float[Tensor, "batch *shape"],
        t: Float[Tensor, "batch"],
        t_next: Float[Tensor, "batch"],
        *conditions: Shaped[Tensor, "batch ..."],
        return_x: bool = True,
    ) -> Sample:
        batch_size = z_t.size(0)
        device = z_t.device

        # Handle label CFG when label conditioning is present.
        has_label_conditioning = len(conditions) >= 2
        if has_label_conditioning:
            cfg_scale = self.label_cfg_scheduler(t).unsqueeze(0) # [1, B]
            drop_mask, (z_t, t, *conditions) = (
                self.prepare_classifier_free_guidance_split(
                    batch_size,
                    device,
                    z_t,
                    t,
                    *conditions,
                    num_conditions=cfg_scale.size(0),
                )
            )
            label_drop_mask = drop_mask[0]
        else:
            cfg_scale = None
            label_drop_mask = None

        mean_theta, v_theta = model(
            z_t,
            t,
            *conditions,
            label_drop_mask=label_drop_mask,
            sample=True,
            use_ema=self.cfg.use_ema,
        )

        if cfg_scale is not None:
            (mean_theta, v_theta), (z_t, t) = self.merge_classifier_free_guidance(
                cfg_scale, mean_theta, v_theta, z_t, t, dim=-1
            )

        # Sample the next z_t
        conditional_p = model.flow.conditional_p(
            mean_theta,
            z_t,
            unsqueeze_as(t, z_t),
            unsqueeze_as(t_next, z_t),
            self.cfg.alpha,
            self.cfg.temperature,
            v_theta=v_theta,
        )
        # no noise when t_next == 0
        z_t_next = torch.where(
            unsqueeze_as(t_next, z_t) > 0, conditional_p.sample(), conditional_p.mean
        )
        state = Sample(z_t=z_t_next, t=t_next)
        if return_x:
            state["x"] = model.flow.get_x(
                unsqueeze_as(t, z_t), zt=z_t, **{model.cfg.parameterization: mean_theta}
            )
        return state

    @abstractmethod
    def sample(
        self,
        model: DenoiserModelWrapper,
        z_t: Float[Tensor, "batch *shape"],
        t: Float[Tensor, "batch"],
        *conditions: Shaped[Tensor, "batch ..."],
        return_intermediate: bool = False,
        return_time: bool = False,
        return_x: bool = False,
        return_zt: bool = True,
    ) -> Iterator[SamplingStepOutput]:
        pass

    def __call__(
        self,
        model: DenoiserModelWrapper,
        z_t: Float[Tensor, "batch *shape"],
        t: Float[Tensor, "batch"],
        *conditions: Shaped[Tensor, "batch ..."],
        return_intermediate: bool = False,
        return_time: bool = False,
        return_x: bool = False,
        return_zt: bool = True,
    ) -> Iterator[SamplingStepOutput]:
        model.flow.on_sampling_start(self.num_noise_level_values)
        res = self.sample(
            model,
            z_t,
            t,
            *conditions,
            return_intermediate=return_intermediate,
            return_time=return_time,
            return_x=return_x,
            return_zt=return_zt,
        )
        model.flow.on_sampling_end()
        return res
