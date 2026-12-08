from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _hadamard(size, device, dtype):
    if size < 4 or size & (size - 1) or (size.bit_length() - 1) % 2:
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")
    seed = torch.ones((4, 4), dtype=dtype, device=device)
    seed.diagonal().fill_(-1)
    seed = seed.flip(1)
    result = seed
    for _ in range((size.bit_length() - 3) // 2):
        result = torch.kron(result, seed)
    return result / size**0.5


def _build_hadamard(size: int, device: str | torch.device = "cpu",
                    dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return _hadamard(size, str(device), dtype)


def _rotate(tensor, matrix, group_size, feature_name, rows=-1):
    if tensor.size(-1) % group_size:
        raise ValueError(f"{feature_name} {tensor.size(-1)} not divisible by group_size {group_size}")
    groups = tensor.reshape(rows, tensor.size(-1) // group_size, group_size)
    return (groups @ matrix.to(tensor)).reshape(tensor.shape)


def _rotate_weight(weight: torch.Tensor, h: torch.Tensor, group_size: int) -> torch.Tensor:
    rows, _ = weight.shape
    return _rotate(weight, h.T, group_size, "in_features", rows)


def _rotate_activation(x: torch.Tensor, h: torch.Tensor, group_size: int) -> torch.Tensor:
    return _rotate(x, h, group_size, "features")
