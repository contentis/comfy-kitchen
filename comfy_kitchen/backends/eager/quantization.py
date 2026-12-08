# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import torch
from torch.nn import functional as F

from ...float_utils import (
    F4_E2M1_MAX, F8_E4M3_MAX, F8_E5M2_MAX, _f32_to_floatx_unpacked,
    e8m0_to_f32, from_blocked, pack_uint4, roundup, to_blocked,
)
from ...scaled_mm_v2 import ScalingType, SwizzleType, scaled_mm_v2
from ...tensor.int8_utils import _build_hadamard, _rotate_activation, _rotate_weight
from .._activations import apply_input_act, apply_residual

DTYPE_CODE_TO_DTYPE = {
    0: torch.float32, 1: torch.float16, 2: torch.bfloat16,
    5: torch.float8_e4m3fn, 6: torch.float8_e5m2,
}
DTYPE_TO_CODE = {dtype: code for code, dtype in DTYPE_CODE_TO_DTYPE.items()}

_E4M3 = torch.float8_e4m3fn
_FP8_FORMATS = {_E4M3: (4, 3, 7, F8_E4M3_MAX), torch.float8_e5m2: (5, 2, 15, F8_E5M2_MAX)}
MXFP8_BLOCK_SIZE = 32


def _fp8_format(dtype):
    if dtype not in _FP8_FORMATS:
        raise ValueError(f"Unsupported output_type: {dtype}. Expected torch.float8_e4m3fn or torch.float8_e5m2")
    return _FP8_FORMATS[dtype]


def quantize_per_tensor_fp8(x: torch.Tensor, scale: torch.Tensor,
                            output_type: torch.dtype = torch.float8_e4m3fn) -> torch.Tensor:
    limit = _fp8_format(output_type)[-1]
    return (x * scale.reciprocal().to(x.dtype)).clamp_(-limit, limit).to(output_type)


def dequantize_per_tensor_fp8(x: torch.Tensor, scale: torch.Tensor,
                              output_type: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return x.to(output_type) * scale.to(output_type)


def stochastic_rounding_fp8(x: torch.Tensor, rng: torch.Tensor,
                            output_type: torch.dtype = torch.float8_e4m3fn) -> torch.Tensor:
    ebits, mbits, bias, limit = _fp8_format(output_type)
    x = x.half()
    mag = x.abs()
    exponent = (mag.log2().floor() + bias).clamp(0, (1 << ebits) - 1)
    normal = exponent != 0
    base = 2.0 ** (exponent - bias)
    small = 2.0 ** (1 - bias)
    levels = 1 << mbits
    scaled = torch.where(normal, (mag / base - 1) * levels, mag / (small / levels))
    fraction = (scaled + rng.to(scaled.dtype) / 256).floor() / levels
    rounded = torch.where(normal, base * (1 + fraction), small * fraction)
    return (x.sign() * rounded).clamp_(-limit, limit).to(output_type)


def _pad_matrix(x, multiple):
    rows, cols = x.shape
    padding = (0, roundup(cols, multiple) - cols, 0, roundup(rows, multiple) - rows)
    return F.pad(x, padding) if any(padding) else x


def quantize_nvfp4(x: torch.Tensor, per_tensor_scale: torch.Tensor, epsilon: float = 0.0,
                    pad_16x: bool = False, hi_first: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    if pad_16x:
        x = _pad_matrix(x, 16)
    blocks = x.reshape(x.size(0), -1, 16)
    peak = blocks.abs().amax(-1).float()
    scales = ((peak / F4_E2M1_MAX) / per_tensor_scale).clamp_max(F8_E4M3_MAX).to(_E4M3)
    total = per_tensor_scale * scales.float()
    zero = total == 0
    values = (blocks.float() / total.masked_fill(zero, 1)[..., None]).masked_fill_(zero[..., None], 0)
    codes = _f32_to_floatx_unpacked(values.clamp_(-6, 6).reshape(x.shape), 2, 1)
    return pack_uint4(codes, hi_first), to_blocked(scales, flatten=False)


@lru_cache(maxsize=None)
def _fp4_table(device, dtype):
    values = (0., .5, 1., 1.5, 2., 3., 4., 6.)
    return torch.tensor(values + tuple(-v for v in values), dtype=dtype, device=device)[:, None]


def dequantize_nvfp4(qx: torch.Tensor, per_tensor_scale: torch.Tensor, block_scales: torch.Tensor,
                      output_type: torch.dtype = torch.bfloat16, hi_first: bool = True) -> torch.Tensor:
    hi, lo = qx >> 4, qx & 15
    codes = torch.stack((hi, lo) if hi_first else (lo, hi), -1).int()
    values = F.embedding(codes, _fp4_table(qx.device, output_type)).reshape(qx.size(0), -1, 16)
    scales = from_blocked(block_scales, qx.size(0), qx.size(1) // 8).to(output_type)
    values = values * (per_tensor_scale.to(output_type) * scales)[..., None]
    return values.flatten(1).to(output_type)


def scaled_mm_nvfp4(a: torch.Tensor, b: torch.Tensor, tensor_scale_a: torch.Tensor,
                    tensor_scale_b: torch.Tensor, block_scale_a: torch.Tensor, block_scale_b: torch.Tensor,
                    bias: torch.Tensor | None = None, out_dtype: torch.dtype | None = None,
                    alpha: torch.Tensor | None = None) -> torch.Tensor:
    recipe = [ScalingType.BlockWise1x16, ScalingType.TensorWise]
    swizzle = [SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE]
    dtype = torch.float4_e2m1fn_x2
    return scaled_mm_v2(a.view(dtype), b.view(dtype).T,
        [block_scale_a.view(-1), tensor_scale_a], [block_scale_b.view(-1), tensor_scale_b],
        bias, out_dtype, recipe, recipe, swizzle, swizzle)


def quantize_mxfp8(x: torch.Tensor, pad_32x: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.ndim == 2, "Input must be 2D"
    if pad_32x:
        x = _pad_matrix(x, 32)
    else:
        assert x.size(1) % 32 == 0, "K dimension must be divisible by 32"
    blocks = x.reshape(x.size(0), x.size(1) // 32, 32)
    peak = blocks.abs().amax(-1)
    exponent = (peak.float() / F8_E4M3_MAX).clamp_min(2**-127).log2().ceil().int() + 127
    codes = exponent.clamp_(0, 254).byte()
    zero = peak == 0
    scales = e8m0_to_f32(codes).masked_fill_(zero, 1)
    values = (blocks.float() / scales[..., None]).masked_fill_(zero[..., None], 0)
    packed_scales = to_blocked(codes.masked_fill_(zero, 0), flatten=False).view(torch.float8_e8m0fnu)
    return values.reshape_as(x).clamp_(-F8_E4M3_MAX, F8_E4M3_MAX).to(_E4M3), packed_scales


def dequantize_mxfp8(qx: torch.Tensor, block_scales: torch.Tensor,
                     output_type: torch.dtype = torch.bfloat16) -> torch.Tensor:
    rows, cols = qx.shape
    codes = from_blocked(block_scales.view(torch.uint8), rows, cols // 32)
    decoded = qx.float().reshape(rows, cols // 32, 32) * e8m0_to_f32(codes)[..., None]
    return decoded.reshape_as(qx).to(output_type)


def scaled_mm_mxfp8(a: torch.Tensor, b: torch.Tensor, block_scale_a: torch.Tensor,
                    block_scale_b: torch.Tensor, bias: torch.Tensor | None = None,
                    out_dtype: torch.dtype | None = None) -> torch.Tensor:
    recipe = ScalingType.BlockWise1x32
    swizzle = SwizzleType.SWIZZLE_32_4_4
    return scaled_mm_v2(a, b.T, block_scale_a, block_scale_b, bias, out_dtype,
                        recipe, recipe, swizzle, swizzle)


@lru_cache(maxsize=None)
def _cuda_device_is_turing(device_index: int) -> bool:
    try:
        return torch.cuda.get_device_capability(device_index) == (7, 5)
    except RuntimeError:
        return False


def _int8_matmul_accumulate(a, b):
    multiply = getattr(torch, "int8_mm", torch._int_mm)
    m, k = a.shape
    n = b.size(1)
    if not m or not k:
        return multiply(a, b)
    # Turing cuBLASLt needs stricter alignment for skinny outputs.
    align_n = 32 if a.is_cuda and _cuda_device_is_turing(a.get_device()) else 8
    add_m = roundup(max(m, 32), 32) - m if a.is_cuda else 0
    add_k, add_n = roundup(k, 8) - k, roundup(n, align_n) - n
    lhs = F.pad(a, (0, add_k, 0, add_m)) if add_m or add_k else a
    rhs = F.pad(b, (0, add_n, 0, add_k)) if add_k or add_n else b
    return multiply(lhs, rhs)[:m, :n]


def mm_int8(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.dtype == b.dtype == torch.int8
    assert a.ndim == b.ndim == 2
    assert a.size(1) == b.size(0), f"K mismatch: {a.size(1)} vs {b.size(0)}"
    return _int8_matmul_accumulate(a, b)


def _seeded_uniform(x, seed):
    generator = torch.Generator(device=x.device).manual_seed(seed)
    return torch.rand(x.shape, dtype=x.dtype, layout=x.layout, device=x.device, generator=generator)


def _round_int8(x, scale, seed):
    divisor = scale.to(x)
    scaled = x / divisor.masked_fill(divisor == 0, torch.finfo(x.dtype).tiny)
    if seed is not None and seed > 0:
        scaled.add_(_seeded_uniform(scaled, seed)).floor_()
    else:
        scaled.round_()
    return scaled.clamp_(-128, 127).to(torch.int8)


def quantize_int8_tensorwise(x: torch.Tensor, scale: torch.Tensor | float | str | None = None,
                             stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    if scale is None or isinstance(scale, str) and scale == "recalculate":
        scale = (x.abs().max().float() / 127).clamp_min_(1e-30)
    elif torch.is_tensor(scale):
        scale = scale.to(device=x.device, dtype=torch.float32)
    else:
        scale = torch.tensor(scale, device=x.device, dtype=torch.float32)
    return _round_int8(x, scale, stochastic_rounding), scale


def quantize_int8_rowwise(x: torch.Tensor,
                          stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    scale = (x.abs().amax(-1, keepdim=True).float() / 127).clamp_min_(1e-30)
    return _round_int8(x, scale, stochastic_rounding), scale


def quantize_and_rotate_rowwise(x: torch.Tensor, h: torch.Tensor, group_size: int,
                                stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize_int8_rowwise(_rotate_activation(x, h, group_size), stochastic_rounding)


def rotate_int8_convrot_weight(weight: torch.Tensor, group_size: int) -> torch.Tensor:
    return _rotate_weight(weight, _build_hadamard(group_size, weight.device, weight.dtype), group_size)


def quantize_int8_convrot_weight(weight: torch.Tensor, group_size: int,
                                 stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize_int8_rowwise(rotate_int8_convrot_weight(weight, group_size), stochastic_rounding)


def dequantize_int8_simple(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.float() * scale


def dequantize_int8_simple_dtype(q: torch.Tensor, scale: torch.Tensor, output_dtype_code: int) -> torch.Tensor:
    return dequantize_int8_simple(q, scale).to(DTYPE_CODE_TO_DTYPE[output_dtype_code])


def dequantize_int8_convrot_weight(q: torch.Tensor, scale: torch.Tensor, group_size: int) -> torch.Tensor:
    return _rotate_weight(q.float() * scale, _build_hadamard(group_size, q.device), group_size)


def dequantize_int8_convrot_weight_dtype(q: torch.Tensor, scale: torch.Tensor, group_size: int,
                                         output_dtype_code: int) -> torch.Tensor:
    return dequantize_int8_convrot_weight(q, scale, group_size).to(DTYPE_CODE_TO_DTYPE[output_dtype_code])


def dequantize_int8_embedding(q: torch.Tensor, scale: torch.Tensor, indices: torch.Tensor,
                              group_size: int, output_dtype_code: int) -> torch.Tensor:
    rows = F.embedding(indices, q).float()
    selected = F.embedding(indices, scale) if scale.ndim >= 2 else scale
    rows = rows * selected.float()
    if group_size > 0:
        h = _build_hadamard(group_size, q.device)
        rows = _rotate_weight(rows.flatten(0, -2) if rows.ndim > 1 else rows[None], h, group_size).reshape_as(rows)
    return rows.to(DTYPE_CODE_TO_DTYPE[output_dtype_code])


def fp16_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None,
                residual: torch.Tensor | None = None, residual_scale: torch.Tensor | None = None) -> torch.Tensor:
    return apply_residual(F.linear(x, weight, bias), residual, residual_scale)


def _scale_accumulators(acc, row_scale, col_scale, dtype):
    rows, cols = acc.shape
    # Limit float32 temporaries for wide model projections.
    chunk = max(1, min(rows, (256 << 20) // (4 * cols)))
    if rows <= chunk:
        return (acc.float() * (row_scale * col_scale)).to(dtype)
    output = torch.empty_like(acc, dtype=dtype, memory_format=torch.contiguous_format)
    for i in range(0, rows, chunk):
        section = slice(i, i + chunk)
        output[section] = acc[section].float() * (row_scale[section] * col_scale)
    return output


def int8_linear(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
                bias: torch.Tensor | None = None, out_dtype: torch.dtype = torch.bfloat16,
                convrot: bool = False, convrot_groupsize: int = 256,
                input_act: str | None = None, input_act_weight: torch.Tensor | None = None,
                input_act_eps: float = 0.0, residual: torch.Tensor | None = None,
                residual_scale: torch.Tensor | None = None) -> torch.Tensor:
    x = apply_input_act(x, input_act, input_act_weight, input_act_eps)
    width = x.size(-1)
    if width != weight.size(-1):
        raise ValueError(f"Input and weight inner dimensions must match, got {width} and {weight.size(-1)}")
    weight = weight.to(x.device).contiguous()
    scale = weight_scale.to(device=x.device, dtype=torch.float32).reshape(-1)
    if scale.numel() not in (1, weight.size(0)):
        raise ValueError(f"INT8 weight scale must be scalar or per-output-channel, got {tuple(scale.shape)} "
                         f"for weight shape {tuple(weight.shape)}")
    flat = x.reshape(-1, width)
    if convrot:
        if width % convrot_groupsize:
            raise ValueError(f"ConvRot group size {convrot_groupsize} does not divide input features {width}")
        flat = _rotate_activation(flat, _build_hadamard(convrot_groupsize, x.device, x.dtype), convrot_groupsize)
    q, row_scale = quantize_int8_rowwise(flat)
    acc = _int8_matmul_accumulate(q, weight.T.contiguous())
    result = _scale_accumulators(acc, row_scale, scale, out_dtype)
    if bias is not None:
        result = result + bias.to(result).reshape(1, -1)
    return apply_residual(result.reshape(*x.shape[:-1], weight.size(0)), residual, residual_scale)


def int8_linear_modulated(x: torch.Tensor, modulation_scale: torch.Tensor,
                          weight: torch.Tensor, weight_scale: torch.Tensor,
                          bias: torch.Tensor | None = None, out_dtype: torch.dtype = torch.bfloat16,
                          convrot: bool = False, convrot_groupsize: int = 256) -> torch.Tensor:
    width = x.size(-1)
    if modulation_scale.numel() != width:
        raise ValueError(f"modulation_scale must contain one batch-one row of {width} values, "
                         f"got {modulation_scale.numel()}")
    return int8_linear(x * (1 + modulation_scale.reshape(width)), weight, weight_scale,
                       bias, out_dtype, convrot, convrot_groupsize)


def int8_linear_rms_modulated(x: torch.Tensor, norm_weight: torch.Tensor, norm_eps: float,
                              modulation_scale: torch.Tensor, weight: torch.Tensor,
                              weight_scale: torch.Tensor, bias: torch.Tensor | None = None,
                              out_dtype: torch.dtype = torch.bfloat16, convrot: bool = False,
                              convrot_groupsize: int = 256) -> torch.Tensor:
    return int8_linear_modulated(F.rms_norm(x, x.shape[-1:], norm_weight, norm_eps),
        modulation_scale, weight, weight_scale, bias, out_dtype, convrot, convrot_groupsize)
