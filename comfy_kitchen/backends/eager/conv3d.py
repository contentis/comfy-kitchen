# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor
from torch.nn.functional import conv3d


def fp16_conv3d(x: Tensor, weight: Tensor, bias: Tensor | None,
                residual: Tensor | None, stride: list[int]) -> Tensor:
    result = conv3d(x, weight, bias, stride)
    if residual is not None:
        result = torch.add(result, residual)
    return result.contiguous(memory_format=torch.channels_last_3d)


def fp16_conv3d_out(x: Tensor, weight: Tensor, bias: Tensor | None, residual: Tensor | None,
                    stride: list[int], out: Tensor) -> None:
    out.copy_(fp16_conv3d(x, weight, bias, residual, stride))
