from dataclasses import dataclass

from ..data_wrapper import DenoiserDataWrapper, DenoiserDataWrapperCfg
from ..model_wrapper import DenoiserModelWrapper, DenoiserModelWrapperCfg
from . import register_runner, Runner, RunnerCfg


@dataclass
class DenoiserRunnerCfg(RunnerCfg[DenoiserDataWrapperCfg, DenoiserModelWrapperCfg]):
    pass


@register_runner("denoiser", DenoiserRunnerCfg)
class DenoiserRunner(
    Runner[DenoiserRunnerCfg, DenoiserDataWrapper, DenoiserModelWrapper]
):
    data_wrapper = DenoiserDataWrapper
    model_wrapper = DenoiserModelWrapper

    def validate_config(self) -> None:
        """Override to add denoiser-specific validations."""
        # Call parent validation first
        super().validate_config()

        cfg = self.cfg
        strategy = cfg.trainer.distributed_strategy

        # Check compatibility with sharded strategies (FSDP and DeepSpeed)
        if strategy.name in {"fsdp", "deep_speed"}:
            strategy_display_name = {"fsdp": "FSDP", "deep_speed": "DeepSpeed"}[
                strategy.name
            ]

            # EMA incompatibility check
            if cfg.model_wrapper.ema:
                raise ValueError(
                    f"EMA (Exponential Moving Average) denoiser is not compatible with {strategy_display_name}. "
                    f"The EMA implementation requires full model parameters on each device, "
                    f"but {strategy_display_name} shards parameters across devices. "
                    f"Please set model_wrapper.ema=false when using {strategy_display_name}."
                )

            # Autoencoder CPU mode compatibility warning
            if cfg.model_wrapper.train.keep_autoencoders_on_cpu:
                self.logger.warning(
                    f"keep_autoencoders_on_cpu=true may conflict with {strategy_display_name} device management. "
                    f"Consider setting keep_autoencoders_on_cpu=false when using {strategy_display_name}."
                )

        # DeepSpeed ZeRO-3 + torch.compile incompatibility check
        if strategy.name == "deep_speed":
            if strategy.zero_stage == 3 and cfg.model_wrapper.train.use_torch_compile:
                raise ValueError(
                    "torch.compile is not compatible with DeepSpeed ZeRO Stage 3. "
                    "The combination can cause compilation and runtime errors. "
                    "Please either set model_wrapper.train.use_torch_compile=false "
                    "or use DeepSpeed ZeRO Stage 1 or 2 instead."
                )
