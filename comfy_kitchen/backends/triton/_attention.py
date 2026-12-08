# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from comfy_kitchen.backends._modulation import adaln_prep_modulation


@triton.jit
def _modulate(X, Scale, Shift, Out, width, scale_group, shift_group, eps,
              Tile: tl.constexpr, Center: tl.constexpr):
    row = tl.program_id(0)
    lanes = tl.arange(0, Tile)
    squares = tl.full((Tile,), 0, tl.float32)
    sums = tl.full((Tile,), 0, tl.float32)
    for start in range(0, width, Tile):
        col = start + lanes
        values = tl.load(X + row * width + col, col < width, 0).to(tl.float32)
        squares += values * values
        if Center:
            sums += values
    mean = tl.sum(sums, 0) / width if Center else 0.0
    variance = tl.maximum(tl.sum(squares, 0) / width - mean * mean, 0.0)
    inv = tl.rsqrt(variance + eps)
    scale_row = (row // scale_group) * width
    shift_row = (row // shift_group) * width
    for start in range(0, width, Tile):
        col = start + lanes
        valid = col < width
        pos = row * width + col
        values = tl.load(X + pos, valid, 0).to(tl.float32)
        gain = 1.0 + tl.load(Scale + scale_row + col, valid, 0).to(tl.float32)
        offset = tl.load(Shift + shift_row + col, valid, 0).to(tl.float32)
        tl.store(Out + pos, (values - mean) * inv * gain + offset, valid)


def _adaptive_norm(x, scale, shift, eps, center):
    width = x.shape[-1]
    rows = x.numel() // width
    scale_rows, scale_group = adaln_prep_modulation(scale, x, rows, width)
    shift_rows, shift_group = adaln_prep_modulation(shift, x, rows, width)
    flat = x.reshape(rows, width).contiguous()
    out = torch.empty_like(flat)
    if rows:
        _modulate[(rows,)](
            flat, scale_rows, shift_rows, out, width, scale_group, shift_group, eps,
            min(triton.next_power_of_2(width), 4096), center,
        )
    return out.reshape(x.shape)


def adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _adaptive_norm(x, scale, shift, eps, True)


def rms_adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _adaptive_norm(x, scale, shift, eps, False)


@triton.jit
def _window(pos, size, Size: tl.constexpr, Causal: tl.constexpr):
    if Causal:
        return tl.maximum(0, pos + 1 - Size), pos + 1
    start = tl.minimum(tl.maximum(0, pos - Size // 2), size - Size)
    return start, start + Size


@triton.jit
def _dot(a, b, IEEE: tl.constexpr):
    if IEEE:
        return tl.dot(a, b, input_precision="ieee")
    return tl.dot(a, b)


@triton.jit
def _neighborhood(Q, K, V, Y, time, height, width, heads, scale,
                  T: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                  CT: tl.constexpr, CH: tl.constexpr, CW: tl.constexpr,
                  D: tl.constexpr, Padded: tl.constexpr, Keys: tl.constexpr, IEEE: tl.constexpr):
    w_first = 16 * tl.program_id(0)
    plane = tl.program_id(1)
    bh = tl.program_id(2)
    batch, head = bh // heads, bh % heads
    t, h = plane // height, plane % height
    w = w_first + tl.arange(0, 16)
    dim = tl.arange(0, Padded)
    valid = (w[:, None] < width) & (dim[None, :] < D)
    query_pos = (((batch * time * height + plane) * width + w[:, None]) * heads + head) * D + dim[None, :]
    query = tl.load(Q + query_pos, valid, 0)
    t0, t1 = _window(t, time, T, CT)
    h0, h1 = _window(h, height, H, CH)
    w0, w1 = _window(tl.minimum(w, width - 1), width, W, CW)
    start, _ = _window(w_first, width, W, CW)
    _, end = _window(tl.minimum(w_first + 15, width - 1), width, W, CW)
    high = tl.full((16,), -3.0e38, tl.float32)
    mass = tl.full((16,), 0, tl.float32)
    result = tl.full((16, Padded), 0, tl.float32)
    for kt in range(t0, t1):
        for kh in range(h0, h1):
            base = ((batch * time + kt) * height + kh) * width
            for chunk in range(start, end, Keys):
                kw = chunk + tl.arange(0, Keys)
                pos = ((base + kw[:, None]) * heads + head) * D + dim[None, :]
                present = (kw[:, None] < end) & (dim[None, :] < D)
                key = tl.load(K + pos, present, 0)
                val = tl.load(V + pos, present, 0)
                visible = (kw[None, :] >= w0[:, None]) & (kw[None, :] < w1[:, None])
                scores = tl.where(visible, _dot(query, tl.trans(key), IEEE) * scale, -3.0e38)
                peak = tl.maximum(high, tl.max(scores, 1))
                keep = tl.exp(high - peak)
                prob = tl.where(visible, tl.exp(scores - peak[:, None]), 0.0)
                mass = mass * keep + tl.sum(prob, 1)
                result = result * keep[:, None] + _dot(prob.to(val.dtype), val, IEEE)
                high = peak
    tl.store(Y + query_pos, result / tl.maximum(mass, 1e-30)[:, None], valid)


def na3d(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kernel_size: list[int],
    is_causal: list[bool] | None = None, scale: float | None = None,
) -> torch.Tensor:
    batch, time, height, width, heads, dim = q.shape
    causal = (False,) * 3 if is_causal is None else tuple(is_causal)
    window = tuple(
        size if past else min(size, extent)
        for size, past, extent in zip(kernel_size, causal, (time, height, width), strict=True)
    )
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.empty_like(q)
    if out.numel():
        keys = max(16, min(32, triton.next_power_of_2(min(width, 16 + window[-1]))))
        grid = (triton.cdiv(width, 16), time * height, batch * heads)
        _neighborhood[grid](
            q, k, v, out, time, height, width, heads, dim ** -0.5 if scale is None else scale,
            *window, *causal, dim, max(16, triton.next_power_of_2(dim)), keys, q.dtype == torch.float32,
        )
    return out
