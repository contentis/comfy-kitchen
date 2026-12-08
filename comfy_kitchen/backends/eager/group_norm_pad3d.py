# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import Tensor
from torch.nn import functional as F


def group_norm_stats3d(x: Tensor, num_groups: int, eps: float) -> Tensor:
    # Each frame has independent group statistics in [B*T, groups, 2] order.
    grouped = x.transpose(1, 2).reshape(x.size(0) * x.size(2), num_groups, -1).float()
    variance, mean = torch.var_mean(grouped, dim=-1, correction=0)
    return torch.stack((mean, (variance + eps).rsqrt()), -1)


def group_norm_silu_pad3d(x: Tensor, weight: Tensor | None, bias: Tensor | None,
                          num_groups: int, eps: float, pad: list[int], silu: bool,
                          zero_pad: bool = False, stats: Tensor | None = None) -> Tensor:
    if min(pad) < 0:
        raise ValueError("group_norm_silu_pad3d: padding must be non-negative")
    batch, channels, time, height, width = x.shape
    result = x
    if weight is not None:
        affine = weight.to(x.dtype)
        offset = None if bias is None else bias.to(x.dtype)
        frames = x.transpose(1, 2).reshape(batch * time, channels, height, width)
        if stats is None:
            frames = F.group_norm(frames, num_groups, affine, offset, eps)
        else:
            if stats.shape != (batch * time, num_groups, 2):
                raise ValueError(f"group_norm_silu_pad3d: stats must be [{batch * time}, {num_groups}, 2]")
            mean, rstd = stats.repeat_interleave(channels // num_groups, dim=1).unbind(-1)
            gain = rstd * affine.float()
            shift = -mean * gain
            if offset is not None:
                shift = shift + offset.float()
            frames = shift[..., None, None].addcmul(frames.float(), gain[..., None, None]).to(x.dtype)
        result = frames.reshape(batch, time, channels, height, width).transpose(1, 2)
    if silu:
        result = F.silu(result)
    *spatial, front = pad
    left, right, top, bottom = spatial
    if any(spatial):
        result = F.pad(result, (left, right, top, bottom, 0, 0), mode="constant" if zero_pad else "reflect")
    if front:
        result = F.pad(result, (0, 0, 0, 0, front, 0))
    result = result.contiguous(memory_format=torch.channels_last_3d)
    return result.clone() if result is x else result


def group_norm_silu_pad3d_out(x: Tensor, weight: Tensor | None, bias: Tensor | None,
                              num_groups: int, eps: float, pad: list[int], silu: bool,
                              zero_pad: bool, out: Tensor, stats: Tensor | None = None) -> None:
    out.copy_(group_norm_silu_pad3d(x, weight, bias, num_groups, eps, pad, silu, zero_pad, stats))
