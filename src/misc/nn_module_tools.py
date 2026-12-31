from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn, Tensor


def convert_to_buffer(module: nn.Module, persistent: bool = True) -> None:
    # Recurse over child modules.
    for name, child in list(module.named_children()):
        convert_to_buffer(child, persistent)

    # Also re-save buffers to change persistence.
    for name, parameter_or_buffer in (
        *module.named_parameters(recurse=False),
        *module.named_buffers(recurse=False),
    ):
        value = parameter_or_buffer.detach().clone()
        delattr(module, name)
        module.register_buffer(name, value, persistent=persistent)


def zero_init(module: nn.Module) -> None:
    for p in module.parameters():
        nn.init.zeros_(p)


def constant_init(module: nn.Module, val: float | int, bias: float | int = 0) -> None:
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def requires_grad(model: nn.Module, flag: bool = True) -> None:
    for p in model.parameters():
        p.requires_grad = flag


def freeze(m: nn.Module | nn.Parameter, eval: bool = True) -> None:
    if isinstance(m, nn.Parameter):
        m.requires_grad = False
    else:
        requires_grad(m, False)
        if eval:
            m.eval()


def unfreeze(m: nn.Module | nn.Parameter, train: bool = True) -> None:
    if isinstance(m, nn.Parameter):
        m.requires_grad = True
    else:
        requires_grad(m, True)
        if train:
            m.train()


def fix_scalar_parameters_for_fsdp(module: nn.Module) -> None:
    """
    Fix FSDP compatibility by converting scalar parameters and buffers to 1D tensors with numel=1.

    FSDP doesn't support scalar parameters/buffers, but some models create them. This function
    finds all scalar parameters and buffers and converts them to equivalent 1D tensors
    with a single element, preserving the same values and gradients.

    IMPORTANT: Apply this fix AFTER loading any checkpoints to avoid shape mismatch issues
    during checkpoint loading.

    Args:
        module: The PyTorch module to fix (modified in-place)

    Example:
        >>> model = SomeModel()
        >>> model.load_state_dict(checkpoint)  # Load checkpoint first
        >>> fix_scalar_parameters_for_fsdp(model)  # Then apply FSDP fix
    """
    # Fix parameters in current module (non-recursive)
    for name, param in module.named_parameters(recurse=False):
        if param.dim() == 0:  # Scalar parameter
            # Convert scalar to 1D tensor with numel=1, preserving gradient info
            new_param = torch.nn.Parameter(param.detach().unsqueeze(0))
            new_param.requires_grad = param.requires_grad
            setattr(module, name, new_param)

    # Fix buffers in current module (non-recursive)
    for name, buffer in module.named_buffers(recurse=False):
        if buffer is not None and buffer.dim() == 0:  # Scalar buffer
            # Convert scalar to 1D tensor with numel=1
            new_buffer = buffer.detach().unsqueeze(0)
            module.register_buffer(name, new_buffer)

    # Recursively process child modules
    for child_module in module.children():
        fix_scalar_parameters_for_fsdp(child_module)


def load_checkpoint(checkpoint_path: Path) -> dict[str, Tensor]:
    if checkpoint_path.suffix == ".safetensors":
        state_dict = load_file(checkpoint_path)
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

    return state_dict


def load_compatible_state_dict(
    module: nn.Module,
    state_dict: dict[str, Tensor],
) -> dict[str, list[str]]:
    """Copy every tensor whose name *and* shape match, and skip the rest.

    `load_state_dict(strict=False)` only tolerates missing/unexpected keys — a
    shape mismatch still raises. This is for warm-starting a model from a
    related-but-not-identical architecture, where some tensors are expected not
    to line up (e.g. a resized bottleneck projection, or a brand-new codebook).

    Returns a report with the `loaded`, `shape_mismatch`, `missing` (in the
    module but not the checkpoint) and `unexpected` key lists, so callers can
    surface exactly what was and was not transferred.
    """
    target = module.state_dict()
    report = {
        "loaded": [],
        "shape_mismatch": [],
        "missing": [],
        "unexpected": [k for k in state_dict if k not in target],
    }

    compatible = {}
    for key, tensor in target.items():
        if key not in state_dict:
            report["missing"].append(key)
        elif state_dict[key].shape != tensor.shape:
            report["shape_mismatch"].append(
                f"{key}: checkpoint {tuple(state_dict[key].shape)} "
                f"vs model {tuple(tensor.shape)}"
            )
        else:
            compatible[key] = state_dict[key]
            report["loaded"].append(key)

    module.load_state_dict(compatible, strict=False)
    return report
