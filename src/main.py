from contextlib import nullcontext

import hydra
from omegaconf import DictConfig

from src.env import DEBUG

if DEBUG:
    from jaxtyping import install_import_hook

    hook = install_import_hook(("src",), "beartype.beartype")
else:
    hook = nullcontext()

with hook:
    from src.config import load_typed_config
    from src.runner import get_runner, RunnerCfg


@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="main",
)
def main(cfg_dict: DictConfig) -> None:
    cfg = load_typed_config(cfg_dict, RunnerCfg)
    runner = get_runner(cfg)
    runner.run()


if __name__ == "__main__":
    main()
