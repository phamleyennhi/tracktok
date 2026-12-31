from dataclasses import dataclass
from typing import Any, Literal, Union

from lightning.pytorch import strategies


@dataclass
class DDPStrategyCfg:
    """Configuration for DDP (Distributed Data Parallel) strategy."""

    name: Literal["ddp"] = "ddp"
    kwargs: dict[str, Any] | None = None


@dataclass
class FSDPStrategyCfg:
    """Configuration for FSDP (Fully Sharded Data Parallel) strategy."""

    name: Literal["fsdp"] = "fsdp"
    # FSDP-specific options
    cpu_offload: bool = False
    mixed_precision: Literal["bf16", "fp16"] | None = None
    sharding_strategy: Literal[
        "FULL_SHARD", "SHARD_GRAD_OP", "NO_SHARD", "HYBRID_SHARD"
    ] = "FULL_SHARD"
    state_dict_type: Literal["full", "local", "sharded"] = "full"
    # Additional kwargs for FSDPStrategy (auto_wrap_policy set automatically)
    kwargs: dict[str, Any] | None = None


@dataclass
class DeepSpeedStrategyCfg:
    """Configuration for DeepSpeed strategy."""

    name: Literal["deep_speed"] = "deep_speed"
    # DeepSpeed configuration options
    config_path: str | None = None  # Path to DeepSpeed JSON config file
    zero_stage: Literal[0, 1, 2, 3] = 2  # ZeRO optimization stage
    offload_optimizer: bool = False
    offload_parameters: bool = False
    partition_activations: bool = False
    cpu_checkpointing: bool = False
    contiguous_gradients: bool = True
    overlap_comm: bool = True
    allgather_partitions: bool = True
    reduce_scatter: bool = True
    allgather_bucket_size: int = 200000000
    reduce_bucket_size: int = 200000000
    # Additional kwargs for DeepSpeedStrategy
    kwargs: dict[str, Any] | None = None


# Union type for all strategy configurations (for dacite and type hints)
StrategyCfg = Union[DDPStrategyCfg, FSDPStrategyCfg, DeepSpeedStrategyCfg]


# Strategy mapping from name to Lightning strategy class
STRATEGIES: dict[str, type[strategies.Strategy]] = {
    "ddp": strategies.DDPStrategy,
    "fsdp": strategies.FSDPStrategy,
}

# Import DeepSpeedStrategy conditionally since it might not be available
try:
    from lightning.pytorch.strategies import DeepSpeedStrategy

    STRATEGIES["deep_speed"] = DeepSpeedStrategy
except ImportError:
    # DeepSpeed not available, will raise error if trying to use it
    pass


def get_distributed_strategy(
    cfg: StrategyCfg, fsdp_auto_wrap_policy: Any | None = None
) -> strategies.Strategy:
    """
    Create a distributed strategy instance from configuration.

    Args:
        cfg: Strategy configuration with name field

    Returns:
        Configured Lightning strategy instance

    Raises:
        ValueError: If strategy name is not supported or DeepSpeed is not available
    """
    strategy_cls = STRATEGIES.get(cfg.name)
    if strategy_cls is None:
        available_strategies = list(STRATEGIES.keys())
        raise ValueError(
            f"Unsupported strategy name: {cfg.name}. "
            f"Available strategies: {available_strategies}"
        )

    # Prepare kwargs based on strategy name
    kwargs = {}

    if cfg.name == "ddp":
        # Add any additional kwargs
        if cfg.kwargs:
            kwargs.update(cfg.kwargs)

    elif cfg.name == "fsdp":
        # FSDP-specific setup
        kwargs["cpu_offload"] = cfg.cpu_offload
        if cfg.mixed_precision is not None:
            kwargs["mixed_precision"] = cfg.mixed_precision
        kwargs["sharding_strategy"] = cfg.sharding_strategy
        kwargs["state_dict_type"] = cfg.state_dict_type

        # Set auto_wrap_policy from model wrapper
        if fsdp_auto_wrap_policy is not None:
            kwargs["auto_wrap_policy"] = fsdp_auto_wrap_policy

        # Add any additional kwargs
        if cfg.kwargs:
            kwargs.update(cfg.kwargs)

    elif cfg.name == "deep_speed":
        # DeepSpeed-specific setup
        if strategy_cls.__name__ != "DeepSpeedStrategy":
            raise ValueError(
                "DeepSpeed is not available. "
                "Please install DeepSpeed to use DeepSpeedStrategy."
            )

        if cfg.config_path is not None:
            # Use external config file
            kwargs["config"] = cfg.config_path
        else:
            # Generate config from dataclass fields
            config = _generate_deepspeed_config(cfg)
            kwargs["config"] = config

        # Add any additional kwargs
        if cfg.kwargs:
            kwargs.update(cfg.kwargs)

    return strategy_cls(**kwargs)


def _generate_deepspeed_config(cfg: DeepSpeedStrategyCfg) -> dict[str, Any]:
    """
    Generate DeepSpeed configuration dictionary from dataclass.

    Note: PyTorch Lightning automatically handles precision, gradient clipping,
    and other trainer settings, so we only configure ZeRO-specific options here.
    """
    config = {
        "zero_optimization": {
            "stage": cfg.zero_stage,
            "contiguous_gradients": cfg.contiguous_gradients,
            "overlap_comm": cfg.overlap_comm,
            "allgather_partitions": cfg.allgather_partitions,
            "reduce_scatter": cfg.reduce_scatter,
            "allgather_bucket_size": cfg.allgather_bucket_size,
            "reduce_bucket_size": cfg.reduce_bucket_size,
        }
    }

    # Add offloading configuration
    if cfg.offload_optimizer:
        config["zero_optimization"]["offload_optimizer"] = {"device": "cpu"}

    if cfg.offload_parameters:
        config["zero_optimization"]["offload_param"] = {"device": "cpu"}

    # Add activation checkpointing if enabled
    if cfg.partition_activations:
        config["activation_checkpointing"] = {
            "partition_activations": True,
            "cpu_checkpointing": cfg.cpu_checkpointing,
            "contiguous_memory_optimization": False,
            "synchronize_checkpoint_boundary": False,
        }

    # Lightning handles precision, gradient clipping, optimizer settings, etc.
    # No need to duplicate trainer configuration here.

    return config


def get_strategy_names() -> list[str]:
    """Get list of available strategy names."""
    return list(STRATEGIES.keys())


def is_deepspeed_available() -> bool:
    """Check if DeepSpeed strategy is available."""
    return "deep_speed" in STRATEGIES


__all__ = [
    "StrategyCfg",
    "DDPStrategyCfg",
    "FSDPStrategyCfg",
    "DeepSpeedStrategyCfg",
    "get_distributed_strategy",
    "get_strategy_names",
    "is_deepspeed_available",
    "STRATEGIES",
]
