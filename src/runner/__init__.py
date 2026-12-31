from src.registry import Registry

from .runner import Runner
from .runner_config import RunnerCfg


_runner_registry = Registry(Runner, RunnerCfg)


def get_runner(cfg: RunnerCfg) -> Runner:
    return _runner_registry.build(cfg)


register_runner = _runner_registry.register


from .autoencoder_runner import AutoencoderRunner, AutoencoderRunnerCfg
from .denoiser_runner import DenoiserRunner, DenoiserRunnerCfg


__all__ = [
    "AutoencoderRunner",
    "AutoencoderRunnerCfg",
    "DenoiserRunner",
    "DenoiserRunnerCfg",
    "Runner",
    "RunnerCfg",
    "get_runner",
    "register_runner",
]
