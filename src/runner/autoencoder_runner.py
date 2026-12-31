from dataclasses import dataclass

from ..data_wrapper import AutoencoderDataWrapper, AutoencoderDataWrapperCfg
from ..model_wrapper import AutoencoderModelWrapper, AutoencoderModelWrapperCfg
from . import register_runner, Runner, RunnerCfg


@dataclass
class AutoencoderRunnerCfg(
    RunnerCfg[AutoencoderDataWrapperCfg, AutoencoderModelWrapperCfg]
):
    pass


@register_runner("autoencoder", AutoencoderRunnerCfg)
class AutoencoderRunner(
    Runner[AutoencoderRunnerCfg, AutoencoderDataWrapper, AutoencoderModelWrapper]
):
    data_wrapper = AutoencoderDataWrapper
    model_wrapper = AutoencoderModelWrapper
