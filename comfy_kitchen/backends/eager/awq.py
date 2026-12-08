# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from ...float_utils import unpack_uint4

_DEFAULT_GROUP = 64


def gemv_awq_w4a16(x: torch.Tensor, qweight: torch.Tensor, wscales: torch.Tensor,
                   wzeros: torch.Tensor, bias: torch.Tensor | None = None,
                   group_size: int = _DEFAULT_GROUP) -> torch.Tensor:
    k = x.size(-1)
    flat = x.reshape(-1, k)
    n, packed_k = qweight.shape
    if k % group_size:
        raise ValueError(f"K={k} not divisible by group_size={group_size}")
    if packed_k * 2 != k:
        raise ValueError(f"qweight K//2={packed_k} inconsistent with x K={k}")
    levels = unpack_uint4(qweight.contiguous().view(torch.uint8), hi_first=False)
    levels = levels.to(wscales.dtype).reshape(n, k // group_size, group_size) - 8
    weight = levels * wscales.T[..., None] + wzeros.T[..., None]
    output = flat.to(wscales.dtype) @ weight.reshape(n, k).T
    if bias is not None:
        output = output + bias
    return output.reshape(*x.shape[:-1], n)
