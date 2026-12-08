# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from comfy_kitchen.backends._activations import apply_input_act, apply_residual
from comfy_kitchen.backends.eager import quantization as eager_quant
from comfy_kitchen.backends.eager.w4a8_int8 import validate_w4a8_operands, w4a8_int8_linear as eager_w4a8
from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation


@triton.jit
def _round_int8(values, lower: tl.constexpr):
    return tl.clamp(libdevice.rint(values.to(tl.float32)), lower, 127.0).to(tl.int8)


@triton.jit
def _quantize_rows(X, Codes, Scales, width, Tile: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, Tile)
    pos = row * width + cols
    values = tl.load(X + pos, cols < width, 0)
    scale = tl.maximum(tl.max(tl.abs(values), 0).to(tl.float32) / 127.0, 1e-30)
    dtype: tl.constexpr = X.dtype.element_ty
    if dtype == tl.float16 or dtype == tl.bfloat16:
        scaled = (values / scale.to(dtype)).to(dtype)
    else:
        scaled = values / scale
    tl.store(Codes + pos, _round_int8(scaled, -128.0), cols < width)
    tl.store(Scales + row, scale)


def _rowwise(x):
    rows, width = x.shape
    x = x.contiguous()
    codes = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    if rows:
        _quantize_rows[(rows,)](x, codes, scales, width, max(128, triton.next_power_of_2(width)))
    return codes, scales


def quantize_int8_rowwise(
    x: torch.Tensor, stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if stochastic_rounding is not None and stochastic_rounding > 0:
        return eager_quant.quantize_int8_rowwise(x, stochastic_rounding=stochastic_rounding)
    return _rowwise(x)


def quantize_and_rotate_rowwise(
    x: torch.Tensor, h: torch.Tensor, group_size: int, stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if stochastic_rounding is not None and stochastic_rounding > 0:
        return eager_quant.quantize_and_rotate_rowwise(x, h, group_size, stochastic_rounding=stochastic_rounding)
    return _rowwise(_rotate_activation(x, h, group_size))


@triton.autotune(
    configs=[
        triton.Config({"M": m, "N": n, "K": k}, num_stages=stages, num_warps=warps)
        for m, n, k, stages, warps in (
            (128, 256, 64, 3, 8),
            (64, 256, 32, 4, 4),
            (128, 128, 32, 4, 4),
            (128, 64, 32, 4, 4),
            (64, 128, 32, 4, 4),
            (128, 32, 32, 4, 4),
        )
    ],
    key=["rows", "cols", "width", "Channel"],
)
@triton.jit
def _scaled_dot(A, B, AS, BS, Bias, Y, rows, cols, width, b_row, b_col,
                Channel: tl.constexpr, HasBias: tl.constexpr,
                M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    tile = tl.program_id(0)
    n_tiles = tl.cdiv(cols, N)
    group_span = n_tiles * 8
    first = tile // group_span * 8
    group_rows = tl.minimum(8, tl.cdiv(rows, M) - first)
    within = tile % group_span
    i = (first + within % group_rows) * M + tl.arange(0, M)
    j = (within // group_rows) * N + tl.arange(0, N)
    lhs = A + (i % rows)[:, None] * width
    rhs = B + (j % cols)[None, :] * b_row
    lane = tl.arange(0, K)
    acc = tl.full((M, N), 0, tl.int32)
    for start in range(0, width, K):
        depth = start + lane
        a = tl.load(lhs + depth[None, :], depth[None, :] < width, 0)
        b = tl.load(rhs + depth[:, None] * b_col, depth[:, None] < width, 0)
        acc = tl.dot(a, b, acc)
    a_scale = tl.load(AS + i, i < rows, 0)
    if Channel:
        b_scale = tl.load(BS + j, j < cols, 0)[None, :]
    else:
        b_scale = tl.load(BS)
    result = acc.to(tl.float32) * (a_scale[:, None] * b_scale)
    if HasBias:
        result += tl.load(Bias + j, j < cols, 0)[None, :]
    tl.store(Y + i[:, None] * cols + j[None, :], result, (i[:, None] < rows) & (j[None, :] < cols))


def int8_linear(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None, out_dtype: torch.dtype = torch.bfloat16,
    convrot: bool = False, convrot_groupsize: int = 256,
    input_act: str | None = None, input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0, residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    x = apply_input_act(x, input_act, input_act_weight, input_act_eps)
    width = x.shape[-1]
    flat = x.reshape(-1, width)
    if convrot:
        h = _build_hadamard(convrot_groupsize, device=x.device, dtype=x.dtype)
        flat = _rotate_activation(flat, h, convrot_groupsize)
    codes, x_scale = _rowwise(flat)
    rows, cols = flat.size(0), weight.size(0)
    if not isinstance(weight_scale, torch.Tensor):
        weight_scale = torch.tensor([weight_scale], device=x.device, dtype=torch.float32)
    channels = weight_scale.numel() != 1
    weight_scale = weight_scale.reshape(cols if channels else 1).contiguous()
    out = torch.empty((rows, cols), device=x.device, dtype=out_dtype)
    if out.numel():
        def grid(meta):
            return (triton.cdiv(rows, meta["M"]) * triton.cdiv(cols, meta["N"]),)
        _scaled_dot[grid](
            codes, weight, x_scale, weight_scale, bias, out,
            rows, cols, width, *weight.stride(), channels, bias is not None,
        )
    return apply_residual(out.reshape(*x.shape[:-1], cols), residual, residual_scale)


@triton.jit
def _decode_codes(Q, S, Table, Y, rows, width, group_size,
                  Bits: tl.constexpr, Lookup: tl.constexpr,
                  Rows: tl.constexpr, Bytes: tl.constexpr):
    row = tl.program_id(0) * Rows + tl.arange(0, Rows)
    byte = tl.program_id(1) * Bytes + tl.arange(0, Bytes)
    valid = (row[:, None] < rows) & (byte[None, :] < width // 2)
    packed_row = row[:, None] * (width * Bits // 8)
    data = tl.load(Q + packed_row + byte[None, :], valid, 0).to(tl.int32)
    first, second = data & 15, (data >> 4) & 15
    if Bits == 6:
        extra = tl.load(Q + packed_row + width // 2 + byte[None, :] // 2, valid, 0).to(tl.int32)
        top = extra >> (4 * (byte[None, :] % 2))
        first |= (top & 3) << 4
        second |= (top & 12) << 2
    scale_pos = row[:, None] * (width // group_size) + (2 * byte[None, :]) // group_size
    scale = tl.load(S + scale_pos, valid, 0)
    if Lookup:
        low = tl.load(Table + first)
        high = tl.load(Table + second)
    else:
        midpoint: tl.constexpr = 1 << (Bits - 1)
        low = first - midpoint
        high = second - midpoint
    start = row[:, None] * width + 2 * byte[None, :]
    tl.store(Y + start, _round_int8(low * scale, -127.0), valid)
    tl.store(Y + start + 1, _round_int8(high * scale, -127.0), valid)


def w4a8_int8_linear(
    x: torch.Tensor, qdata: torch.Tensor, s_rel: torch.Tensor, s_channel: torch.Tensor,
    codebook: torch.Tensor | None = None, correction: torch.Tensor | None = None,
    bias: torch.Tensor | None = None, group_size: int = 16, convrot_groupsize: int = 256,
    out_dtype: torch.dtype = torch.bfloat16, input_act: str | None = None,
    input_act_weight: torch.Tensor | None = None, input_act_eps: float = 0.0,
    residual: torch.Tensor | None = None, residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    x = apply_input_act(x, input_act, input_act_weight, input_act_eps)
    rows, width, bits = validate_w4a8_operands(
        qdata, s_rel, s_channel, codebook, correction, group_size, convrot_groupsize,
    )
    if x.size(-1) != width:
        raise ValueError(f"Input K={x.size(-1)} does not match qdata K={width}")
    if correction is not None:
        out = eager_w4a8(
            x, qdata, s_rel, s_channel, codebook, correction, bias, group_size, convrot_groupsize, out_dtype,
        )
    else:
        weight = torch.empty((rows, width), device=qdata.device, dtype=torch.int8)
        if rows:
            table = None if codebook is None else codebook.float().contiguous()
            grid = (triton.cdiv(rows, 32), triton.cdiv(width, 256))
            _decode_codes[grid](
                qdata.contiguous(), s_rel.float().contiguous(), table, weight,
                rows, width, group_size, bits, table is not None, 32, 128,
            )
        out = int8_linear(x, weight, s_channel, bias, out_dtype, True, convrot_groupsize)
    return apply_residual(out, residual, residual_scale)
