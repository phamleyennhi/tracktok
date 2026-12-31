from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TypeVar

from dacite import Config, from_dict
from omegaconf import DictConfig, OmegaConf

from src.registry import get_type_hooks


CASTS = [Enum, Path, tuple]
TYPE_HOOKS = {}


T = TypeVar("T")


def load_typed_config(
    cfg: DictConfig,
    data_class: type[T],
    extra_casts: list[type] = [],
    extra_type_hooks: dict = {},
) -> T:
    """Ensures that type hooks are applied for even the passed data_class."""

    @dataclass
    class WrappedCfg:
        cfg: data_class

    casts = CASTS + extra_casts
    type_hooks = TYPE_HOOKS | extra_type_hooks
    config = Config(type_hooks=type_hooks, cast=casts, strict=True)
    wrapped: WrappedCfg = from_dict(
        WrappedCfg,
        {"cfg": OmegaConf.to_container(cfg)},
        config=Config(
            type_hooks=type_hooks | get_type_hooks(config), cast=casts, strict=True
        ),
    )
    return wrapped.cfg


CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def compose_experiment(experiment: str, overrides: list[str] | tuple[str, ...] = ()) -> DictConfig:
    """Compose config/main.yaml with `+experiment=<experiment>` (as `python -m src.main` does).

    Works both from plain scripts and from inside a @hydra.main app on config/.
    """
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    overrides = [f"+experiment={experiment}", *overrides]
    if GlobalHydra.instance().is_initialized():
        return compose(config_name="main", overrides=overrides)
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name="main", overrides=overrides)


def experiment_autoencoder_config(experiment: str) -> dict:
    """The `model_wrapper.autoencoder` block of a tokenizer training experiment."""
    cfg = compose_experiment(experiment)
    return OmegaConf.to_container(cfg.model_wrapper.autoencoder, resolve=True)


def released_checkpoint(experiment: str) -> Path:
    """Map the training config identifier to its release artifact."""
    path = Path(experiment)
    if path.parent.name == "vae_16x128x128":
        group = path.parent.parent
        if group.name == "autoencoder":
            group = group / "ucf101_k600"
        path = group / path.name
    return Path("checkpoints") / path.with_suffix(".ckpt")
