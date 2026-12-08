# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from itertools import product
from math import prod

import torch
from torch.nn.functional import scaled_dot_product_attention

NA_SCORE_BUDGET = 2**25
NA_KV_STACK_BUDGET = 2**28


def _tile_axes(dims, widths):
    tiles = list(dims)
    while prod(tiles) * prod(min(d, t + k - 1) for d, t, k in zip(dims, tiles, widths)) > NA_SCORE_BUDGET:
        axis = max(range(3), key=lambda i: tiles[i] / widths[i])
        if tiles[axis] <= 1:
            break
        tiles[axis] = (tiles[axis] + 1) // 2
    return tiles


def _axis_regions(length, size, width, causal):
    if causal:
        starts = [max(0, i - width + 1) for i in range(length)]
        ends = list(range(1, length + 1))
    else:
        starts = [max(0, min(i - width // 2, length - width)) for i in range(length)]
        ends = [i + width for i in starts]
    for begin in range(0, length, size):
        end = min(begin + size, length)
        first, last = starts[begin], ends[end - 1]
        geometry = tuple((starts[i] - first, ends[i] - first) for i in range(begin, end))
        yield slice(begin, end), slice(first, last), geometry


def _mask(geometry, q):
    axes = []
    for bounds in geometry:
        start, stop = torch.tensor(bounds, device=q.device).T
        keys = torch.arange(max(end for _, end in bounds), device=q.device)
        axes.append((keys >= start[:, None]) & (keys < stop[:, None]))
    t, h, w = axes
    valid = t[:, None, None, :, None, None] & h[None, :, None, None, :, None] & w[None, None, :, None, None, :]
    valid = valid.flatten(3).flatten(0, 2)
    return q.new_zeros(valid.shape).masked_fill_(~valid, torch.finfo(q.dtype).min)[None, None]


def na3d(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kernel_size: list[int],
         is_causal: list[bool] | None = None, scale: float | None = None) -> torch.Tensor:
    batch, time, height, width, heads, dim = q.shape
    dims = (time, height, width)
    causal = (False,) * 3 if is_causal is None else is_causal
    kernels = [min(d, w) for d, w in zip(dims, kernel_size, strict=True)]
    scale = dim ** -0.5 if scale is None else scale
    if scale != 1:
        q = q * scale

    # Regions sharing a relative window use a single additive SDPA mask.
    regions = [_axis_regions(d, t, w, c)
               for d, t, w, c in zip(dims, _tile_axes(dims, kernels), kernels, causal, strict=True)]
    layout = {}
    for region in product(*regions):
        source, context, shape = map(tuple, zip(*region))
        layout.setdefault(shape, []).append((source, context))

    out = v.new_empty(q.shape)
    for geometry, regions in layout.items():
        mask = _mask(geometry, q)
        nq, nk = mask.shape[-2:]
        step = 1
        if q.is_cuda:
            step = max(1, NA_KV_STACK_BUDGET // max(1, 2 * batch * heads * nk * dim))
        for start in range(0, len(regions), step):
            chunk = regions[start:start + step]
            operands = []
            for tensor, axis, length in ((q, 0, nq), (k, 1, nk), (v, 1, nk)):
                tiles = torch.stack([tensor[(slice(None), *r[axis])] for r in chunk])
                operands.append(tiles.movedim(5, 2).reshape(len(chunk) * batch, heads, length, dim))
            values = scaled_dot_product_attention(*operands, attn_mask=mask, scale=1.)
            result = values.reshape(len(chunk), batch, heads, *(len(g) for g in geometry), dim).movedim(2, 5)
            for value, (region, _) in zip(result, chunk):
                out[(slice(None), *region)] = value
    return out
