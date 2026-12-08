# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from comfy_kitchen._rope_utils import check_rope_inplace, detect_rms_rope_bnhd
from comfy_kitchen.backends.eager import rope as eager

_COMPUTE = {
    torch.float32: tl.float32,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
}


@triton.jit
def _coordinates(row, dim1, dim2):
    return row // (dim1 * dim2), row // dim2 % dim1, row % dim2


@triton.jit
def _base(b, i, j, strides):
    return b * strides[0] + i * strides[1] + j * strides[2]


@triton.jit
def _pair(p, half, Split: tl.constexpr):
    if Split:
        return p, p + half
    return 2 * p, 2 * p + 1


@triton.jit
def _matrix(F, b, i, j, pair, mask, sf):
    ptr = F + _base(b, i, j, sf) + pair * sf[3]
    return (
        tl.load(ptr, mask, 0), tl.load(ptr + sf[5], mask, 0),
        tl.load(ptr + sf[4], mask, 0), tl.load(ptr + sf[4] + sf[5], mask, 0),
    )


@triton.jit
def _store_pair(Y, dest, first, second, mask, coeff, x0, x1, Compute: tl.constexpr):
    x0 = x0.to(Compute)
    x1 = x1.to(Compute)
    tl.store(Y + dest + first, coeff[0] * x0 + coeff[1] * x1, mask)
    tl.store(Y + dest + second, coeff[2] * x0 + coeff[3] * x1, mask)


@triton.jit
def _rotate_tile(X, Y, sx, sy, b, i, j, a, c, mask, coeff, Compute: tl.constexpr):
    src = X + _base(b, i, j, sx)
    x0 = tl.load(src + a * sx[3], mask, 0)
    x1 = tl.load(src + c * sx[3], mask, 0)
    _store_pair(Y, _base(b, i, j, sy), a * sy[3], c * sy[3], mask, coeff, x0, x1, Compute)


@triton.jit
def _rotary(X, X2, F, Y, Y2, sx, sy, sy2, sf, dim1, dim2, half, pairs,
            Tile: tl.constexpr, Split: tl.constexpr, Compute: tl.constexpr, Paired: tl.constexpr):
    index = tl.program_id(0) * Tile + tl.arange(0, Tile)
    mask = index < pairs
    p = index % half
    b, i, j = _coordinates(index // half, dim1, dim2)
    a, c = _pair(p, half, Split)
    coeff = _matrix(F, b, i, j, p, mask, sf)
    _rotate_tile(X, Y, sx, sy, b, i, j, a, c, mask, coeff, Compute)
    if Paired:
        _rotate_tile(X2, Y2, sx, sy2, b, i, j, a, c, mask, coeff, Compute)


@triton.jit
def _normalized_rotary(X, F, Scale, Y, sx, sy, sf, dim1, dim2, half, eps,
                       Tile: tl.constexpr, Split: tl.constexpr,
                       Compute: tl.constexpr, Normal: tl.constexpr):
    b, i, j = _coordinates(tl.program_id(0), dim1, dim2)
    src = X + _base(b, i, j, sx)
    p = tl.arange(0, Tile)
    mask = p < half
    a, c = _pair(p, half, Split)
    full = tl.arange(0, 2 * Tile)
    values = tl.load(src + full * sx[3], full < 2 * half, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(values * values, 0) / (2 * half) + eps)
    x0 = tl.load(src + a * sx[3], mask, 0).to(tl.float32)
    x1 = tl.load(src + c * sx[3], mask, 0).to(tl.float32)
    g0 = tl.load(Scale + a, mask, 0).to(tl.float32)
    g1 = tl.load(Scale + c, mask, 0).to(tl.float32)
    n0 = (x0 * inv * g0).to(Normal)
    n1 = (x1 * inv * g1).to(Normal)
    _store_pair(
        Y, _base(b, i, j, sy), a * sy[3], c * sy[3], mask,
        _matrix(F, b, i, j, p, mask, sf), n0, n1, Compute,
    )


def _strides(x, ndim):
    return (0,) * (ndim - x.ndim) + x.stride()


def _frequency_strides(freqs):
    sizes = (1,) * (6 - freqs.ndim) + freqs.shape
    strides = _strides(freqs, 6)
    return tuple(0 if i < 3 and size == 1 else stride for i, (size, stride) in enumerate(zip(sizes, strides)))


def _launch(x, freqs, split, inplace, second=None):
    batch, dim1, dim2, width = (1,) * (4 - x.ndim) + x.shape
    out = x if inplace else torch.empty_like(x)
    out2 = second if second is None or inplace else torch.empty_like(second)
    pairs = batch * dim1 * dim2 * (width // 2)
    if pairs:
        tile = 256 if pairs < 4096 else 512 if pairs < 32768 else 1024
        _rotary[(triton.cdiv(pairs, tile),)](
            x, second, freqs, out, out2,
            _strides(x, 4), _strides(out, 4), _strides(out2 if out2 is not None else out, 4),
            _frequency_strides(freqs), dim1, dim2, width // 2, pairs, tile, split,
            _COMPUTE.get(freqs.dtype, tl.float32), second is not None,
        )
    return out, out2


def _apply(xs, freqs, split=False, inplace=False):
    if inplace:
        check_rope_inplace(*xs, readonly=(freqs,))
    x = xs[0]
    if len(xs) == 1:
        return _launch(x, freqs, split, inplace)[0]
    y = xs[1]
    if (x.shape, x.stride()) == (y.shape, y.stride()):
        return _launch(x, freqs, split, inplace, y)
    return tuple(_launch(t, freqs, split, inplace)[0] for t in xs)


def _normalized(x, freqs, scale, eps, split, inplace):
    batch, dim1, dim2, width = x.shape
    if detect_rms_rope_bnhd(x, freqs) is None:
        raise ValueError("RMS-RoPE frequencies are not broadcastable to input")
    out = x if inplace else torch.empty_like(x)
    rows = batch * dim1 * dim2
    if rows:
        _normalized_rotary[(rows,)](
            x, freqs, scale.contiguous(), out, x.stride(), out.stride(),
            _frequency_strides(freqs), dim1, dim2, width // 2, eps,
            triton.next_power_of_2(width // 2), split, _COMPUTE.get(freqs.dtype, tl.float32),
            _COMPUTE.get(x.dtype, tl.float32),
        )
    return out


def _norm_one(x, freqs, scale, eps, split=False, inplace=False):
    if inplace:
        check_rope_inplace(x, readonly=(freqs, scale))
    return _normalized(x, freqs, scale, eps, split, inplace)


def _norm_pair(q, k, freqs, q_scale, k_scale, eps, split=False, inplace=False, rot_dim=0):
    k_scale = q_scale if k_scale is None else k_scale
    if rot_dim and rot_dim != q.shape[-1]:
        partial = eager.rms_rope_split_half_ if inplace else eager.rms_rope_split_half
        return partial(q, k, freqs, q_scale, k_scale, eps, rot_dim=rot_dim)
    if inplace:
        check_rope_inplace(q, k, readonly=(freqs, q_scale, k_scale))
    return (
        _normalized(q, freqs, q_scale, eps, split, inplace),
        _normalized(k, freqs, k_scale, eps, split, inplace),
    )


def apply_rope1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _apply((x,), freqs_cis)


def apply_rope1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _apply((x,), freqs_cis, inplace=True)


def apply_rope_split_half1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _apply((x,), freqs_cis, split=True)


def apply_rope_split_half1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _apply((x,), freqs_cis, split=True, inplace=True)


def apply_rope(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _apply((xq, xk), freqs_cis)


def apply_rope_(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _apply((xq, xk), freqs_cis, inplace=True)


def apply_rope_split_half(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _apply((xq, xk), freqs_cis, split=True)


def apply_rope_split_half_(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _apply((xq, xk), freqs_cis, split=True, inplace=True)


def rms_rope1(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-6,
) -> torch.Tensor:
    return _norm_one(x, freqs_cis, scale, epsilon)


def rms_rope1_(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-6,
) -> torch.Tensor:
    return _norm_one(x, freqs_cis, scale, epsilon, inplace=True)


def rms_rope_split_half1(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-6,
) -> torch.Tensor:
    return _norm_one(x, freqs_cis, scale, epsilon, split=True)


def rms_rope_split_half1_(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-6,
) -> torch.Tensor:
    return _norm_one(x, freqs_cis, scale, epsilon, split=True, inplace=True)


def rms_rope(
    q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None, epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _norm_pair(q, k, freqs_cis, q_scale, k_scale, epsilon)


def rms_rope_(
    q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None, epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _norm_pair(q, k, freqs_cis, q_scale, k_scale, epsilon, inplace=True)


def rms_rope_split_half(
    q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None, epsilon: float = 1e-6, rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _norm_pair(q, k, freqs_cis, q_scale, k_scale, epsilon, split=True, rot_dim=rot_dim)


def rms_rope_split_half_(
    q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None, epsilon: float = 1e-6, rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _norm_pair(q, k, freqs_cis, q_scale, k_scale, epsilon, split=True, inplace=True, rot_dim=rot_dim)
