import torch
from jaxtyping import Float, Integer
from torch import Tensor


def right_broadcasting_gather_(input: Tensor, dim: int, index: Tensor) -> Tensor:
    """
    Accepts input and index shapes that are broadcastable to the right (unlike PyTorch to the left)!
    """
    input_dims = input.shape
    dims = index.shape
    nrdim = index.ndim - 1
    if dim < 0:
        dim = input.ndim + dim
    max_dim = max(dims[:dim] + dims[dim:])
    dummy_idx = torch.arange(max_dim, device=index.device)
    dummy_zero = dummy_idx[:1]
    return input[
        tuple(
            (
                dummy_zero
                if input_dims[i] == 1
                else dummy_idx[: dims[i]].view(*(i * (1,)), -1, *((nrdim - i) * (1,)))
            ).expand(dims)
            for i in range(dim)
        )
        + (index,)
        + tuple(
            (
                dummy_zero
                if input_dims[i] == 1
                else dummy_idx[: dims[i]].view(*(i * (1,)), -1, *((nrdim - i) * (1,)))
            ).expand(dims)
            for i in range(dim + 1, index.ndim)
        )
        + (input.ndim - index.ndim) * (slice(None),)
    ]


def unsqueeze_multi_dims(
    t: Tensor,
    n: int,
    i: int | None = None,
) -> Tensor:
    """
    Arguments:
        t: [d_{0}, ..., d_{n}]
    Returns:
        [d_{0}, ..., d_{i-1}, *(n * (1,)), d_{i}, ..., d_{n}]
    """
    if i is None:
        i = t.ndim
    if i < 0:
        i += t.ndim + 1
        assert i >= 0
    return t[i * (slice(None),) + n * (None,)]


def unsqueeze_as(a: Tensor, b: Tensor, i: int | None = None) -> Tensor:
    """
    Arguments:
        a: [d_{0}, ..., d_{i}]
        b: [d_{0}, ... d_{n}]
        with i <= n
    Returns:
        a: [d_{0}, ..., d_{i}, *((n-i) * (1,))]
    """
    return unsqueeze_multi_dims(a, b.ndim - a.ndim, i)


def batched_seeded_randn(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    seed: Integer[Tensor, "batch"] | None = None,
) -> Float[Tensor, "batch *shape"]:
    if seed is not None:
        if seed.ndim != 1:
            raise ValueError(f"Seed must be 1D, got {seed.ndim}D")
        if seed.shape[0] != shape[0]:
            raise ValueError(
                f"Seed batch dimension {seed.shape[0]} must match batch dim {shape[0]} of shape {shape}"
            )
        res = torch.empty(shape, dtype=dtype, device=device)
        for i, s in enumerate(seed):
            res[i] = torch.randn(
                shape[1:],
                generator=torch.Generator(device).manual_seed(int(s.item())),
                device=device,
            )
        return res

    return torch.randn(shape, dtype=dtype, device=device)
