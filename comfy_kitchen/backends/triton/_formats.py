# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from comfy_kitchen.float_utils import F8_E4M3_MAX, F8_E5M2_MAX


@triton.jit
def _tensor_scale(X, Scale, Y, count, limit, Tile: tl.constexpr, Quantize: tl.constexpr):
    index = tl.program_id(0) * Tile + tl.arange(0, Tile)
    present = index < count
    values = tl.load(X + index, mask=present, other=0.0).to(tl.float32)
    scale = tl.load(Scale)
    if Quantize:
        scaled = values / scale
        result = tl.maximum(-limit, tl.minimum(limit, scaled))
    else:
        result = values * scale
    tl.store(Y + index, result, present)


def _scaled_fp8(x, scale, dtype, maximum=None):
    flat = x.contiguous().flatten()
    out = torch.empty_like(flat, dtype=dtype)
    n = flat.numel()
    tile = 128 * (1 << sum(n >= threshold for threshold in (32768, 131072, 524288)))
    _tensor_scale[(triton.cdiv(n, tile),)](
        flat, scale, out, n, maximum or 0.0, Tile=tile, Quantize=maximum is not None,
    )
    return out.view(x.shape)


def quantize_per_tensor_fp8(
    x: torch.Tensor, scale: torch.Tensor, output_type: torch.dtype = torch.float8_e4m3fn,
) -> torch.Tensor:
    maximum = {torch.float8_e4m3fn: F8_E4M3_MAX, torch.float8_e5m2: F8_E5M2_MAX}.get(output_type)
    if maximum is None:
        raise ValueError(
            f"Unsupported output_type: {output_type}. Expected torch.float8_e4m3fn or torch.float8_e5m2"
        )
    return _scaled_fp8(x, scale, output_type, maximum)


def dequantize_per_tensor_fp8(
    x: torch.Tensor, scale: torch.Tensor, output_type: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return _scaled_fp8(x, scale, output_type)


@triton.jit
def _scale_index(row, group, blocks):
    # Each 128x4 tile stores its scale bytes with row coordinates ordered as (row % 32, row // 32).
    tile = (row // 128) * blocks + group // 4
    return tile * 512 + (row % 32) * 16 + (row // 32 % 4) * 4 + group % 4


@triton.jit
def _pack_fp4(high, low):
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 byte; cvt.rn.satfinite.e2m1x2.f32 byte, $1, $2; mov.b16 $0, {byte, 0}; }",
        constraints="=h,f,f", args=[high, low], dtype=tl.uint16, is_pure=True, pack=1,
    )
    return packed.to(tl.uint8)


@triton.jit
def _encode_blocks(X, Y, Scales, GlobalScale, width, groups, tiles,
                   Size: tl.constexpr, Groups: tl.constexpr, FP4: tl.constexpr, HighFirst: tl.constexpr):
    row = tl.program_id(0)
    group = tl.program_id(1) * Groups + tl.arange(0, Groups)
    valid = group < groups
    col = tl.arange(0, Size)
    index = row * width + group[:, None] * Size + col[None, :]
    values = tl.load(X + index, valid[:, None], 0).to(tl.float32)
    peak = tl.max(tl.abs(values), axis=1)
    if FP4:
        outer = tl.load(GlobalScale)
        local = tl.minimum((peak / 6.0) / outer, 448.0).to(tl.float8e4nv)
        factor = local.to(tl.float32) * outer
        cutoff = 1e-10
    else:
        ratio = tl.clamp(peak / 448.0, 2.0 ** (-127), 2.0 ** 127)
        local = tl.clamp(tl.ceil(tl.log2(ratio)).to(tl.int32) + 127, 0, 254).to(tl.uint8)
        factor = tl.exp2(local.to(tl.float32) - 127.0)
        cutoff = 1e-30
    tl.store(Scales + _scale_index(row, group, tiles), local, valid)
    small = factor[:, None] < cutoff
    scaled = tl.where(small, 0.0, values / tl.where(small, 1.0, factor[:, None]))
    if FP4:
        even, odd = tl.split(tl.reshape(scaled, (Groups, Size // 2, 2)))
        code = _pack_fp4(even, odd) if HighFirst else _pack_fp4(odd, even)
        col_byte = tl.arange(0, Size // 2)
        packed_index = row * (width // 2) + group[:, None] * (Size // 2) + col_byte[None, :]
        tl.store(Y + packed_index, code, valid[:, None])
    else:
        tl.store(Y + index, tl.clamp(scaled, -448.0, 448.0), valid[:, None])


def _encode(x, size, pad, global_scale, fp4, high_first):
    if pad:
        rows, cols = x.shape
        padding = (0, -cols % size, 0, -rows % size)
        if any(padding):
            x = torch.nn.functional.pad(x, padding)
    if fp4:
        original = x.shape
        x = x.reshape(original[0], -1, size).flatten(1)
    x = x.contiguous()
    rows, width = x.shape
    groups = width // size
    tiles = triton.cdiv(groups, 4)
    output = torch.empty(
        (rows, width // 2 if fp4 else width),
        dtype=torch.uint8 if fp4 else torch.float8_e4m3fn, device=x.device,
    )
    scales = torch.zeros(
        (triton.cdiv(rows, 128) * 128, tiles * 4),
        device=x.device, dtype=torch.float8_e4m3fn if fp4 else torch.uint8,
    )
    blocks = rows * groups
    if blocks:
        per_program = 1 if blocks < 1024 else 2 if blocks < 4096 else 4
        _encode_blocks[(rows, triton.cdiv(groups, per_program))](
            x, output, scales, global_scale, width, groups, tiles, size, per_program, fp4, high_first,
        )
    if fp4:
        return output.reshape(*original[:-1], original[-1] // 2), scales
    return output, scales.view(torch.float8_e8m0fnu)


def quantize_nvfp4(
    x: torch.Tensor, per_tensor_scale: torch.Tensor, epsilon: float = 0.0,
    pad_16x: bool = False, hi_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    # The NVFP4 scale cutoff is fixed, independent of epsilon.
    return _encode(x, 16, pad_16x, per_tensor_scale, True, hi_first)


def quantize_mxfp8(x: torch.Tensor, pad_32x: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    return _encode(x, 32, pad_32x, None, False, False)


@triton.jit
def _unpack_fp4(code):
    halves = tl.inline_asm_elementwise(
        """{
            .reg .b8 b<4>;
            mov.b32 {b0,b1,b2,b3}, $4;
            cvt.rn.f16x2.e2m1x2 $0, b0;
            cvt.rn.f16x2.e2m1x2 $1, b1;
            cvt.rn.f16x2.e2m1x2 $2, b2;
            cvt.rn.f16x2.e2m1x2 $3, b3;
        }""",
        constraints="=r,=r,=r,=r,r", args=[code], dtype=tl.uint32, is_pure=True, pack=4,
    )
    hi = (halves >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    lo = halves.to(tl.uint16).to(tl.float16, bitcast=True)
    return hi.to(tl.float32), lo.to(tl.float32)


@triton.jit
def _decode_fp4(Q, Scales, Outer, Out, count, packed_width, groups, tiles, HighFirst: tl.constexpr):
    byte = tl.program_id(0) * 128 + tl.arange(0, 128)
    valid = byte < count
    group = byte % packed_width // 8
    scale_offset = _scale_index(byte // packed_width, group, tiles)
    scale = tl.load(Scales + scale_offset, valid & (group < groups), 1.0).to(tl.float32)
    outer = tl.load(Outer)
    high, low = _unpack_fp4(tl.load(Q + byte, valid, 0))
    even, odd = (high, low) if HighFirst else (low, high)
    tl.store(Out + 2 * byte, even * scale * outer, valid)
    tl.store(Out + 2 * byte + 1, odd * scale * outer, valid)


def dequantize_nvfp4(
    qx: torch.Tensor, per_tensor_scale: torch.Tensor, block_scales: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16, hi_first: bool = True,
) -> torch.Tensor:
    width = qx.shape[-1]
    out = torch.empty((*qx.shape[:-1], 2 * width), dtype=output_type, device=qx.device)
    if qx.numel():
        groups = width // 8
        _decode_fp4[(triton.cdiv(qx.numel(), 128),)](
            qx, block_scales, per_tensor_scale, out, qx.numel(), width, groups,
            triton.cdiv(groups, 4), hi_first,
        )
    return out
