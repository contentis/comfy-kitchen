# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch

from ...tensor.int8_utils import _build_hadamard, _rotate_activation, _rotate_weight
from .quantization import _seeded_uniform
from .svdquant import _INT4_GROUP_SIZE, _pack_int4_row_major, _unpack_int4_row_major


def validate_w4a4_shape(tensor: torch.Tensor, convrot_groupsize: int, quant_group_size: int) -> None:
    if tensor.ndim != 2:
        raise ValueError(f"ConvRot W4A4 expects a 2D tensor, got shape {tuple(tensor.shape)}")
    width = tensor.size(-1)
    for name, size in (("convrot_groupsize", convrot_groupsize), ("quant_group_size", quant_group_size)):
        if width % size:
            raise ValueError(f"in_features {width} not divisible by {name} {size}")


def _quantize_signed_int4_rowwise_unpacked(x: torch.Tensor, stochastic_rounding: int | None = 0):
    rows, _ = x.shape
    scale = x.abs().amax(-1, keepdim=True).clamp_min_(1e-10) / 7
    codes = x / scale
    if stochastic_rounding is not None and stochastic_rounding > 0:
        codes.add_(_seeded_uniform(codes, stochastic_rounding)).floor_()
    else:
        codes.round_()
    return codes.clamp_(-7, 7).to(torch.int8), scale.reshape(rows).float()


def quantize_signed_int4_rowwise(x: torch.Tensor, stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    codes, scale = _quantize_signed_int4_rowwise_unpacked(x, stochastic_rounding)
    return _pack_int4_row_major(codes), scale


def prepare_int4_weight_for_int8_linear(weight: torch.Tensor) -> torch.Tensor:
    if weight.ndim != 2:
        raise ValueError("prepared INT4 fallback weight expects a 2D tensor")
    return _unpack_int4_row_major(weight)


def _check_group(size):
    if size != _INT4_GROUP_SIZE:
        raise ValueError(f"int4 MMA kernel requires quant_group_size {_INT4_GROUP_SIZE}")


def quantize_convrot_w4a4_weight(weight: torch.Tensor, convrot_groupsize: int = 256,
                                quant_group_size: int = _INT4_GROUP_SIZE,
                                stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    _check_group(quant_group_size)
    validate_w4a4_shape(weight, convrot_groupsize, quant_group_size)
    matrix = _build_hadamard(convrot_groupsize, weight.device, weight.dtype)
    return quantize_signed_int4_rowwise(_rotate_weight(weight, matrix, convrot_groupsize), stochastic_rounding)


def dequantize_convrot_w4a4_weight(qdata: torch.Tensor, scales: torch.Tensor, convrot_groupsize: int = 256,
                                  quant_group_size: int = _INT4_GROUP_SIZE,
                                  output_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    _check_group(quant_group_size)
    codes = _unpack_int4_row_major(qdata).float()
    rotated = codes * scales.to(codes).reshape(-1, 1)
    return _rotate_weight(rotated, _build_hadamard(convrot_groupsize, qdata.device), convrot_groupsize).to(output_dtype)


def _linear_codes(codes, weight, row_scale, col_scale, bias, dtype):
    out = codes.to(dtype) @ _unpack_int4_row_major(weight).to(dtype).T
    out = out * row_scale.reshape(-1, 1).to(out)
    out = out * col_scale.reshape(1, -1).to(out)
    return out if bias is None else out + bias.reshape(1, -1).to(out)


def int4_linear(x_qdata: torch.Tensor, weight: torch.Tensor, x_scale: torch.Tensor,
                weight_scale: torch.Tensor, bias: torch.Tensor | None, out_dtype: torch.dtype) -> torch.Tensor:
    return _linear_codes(_unpack_int4_row_major(x_qdata), weight, x_scale, weight_scale, bias, out_dtype)


def convrot_w4a4_linear(x: torch.Tensor, qweight: torch.Tensor, wscales: torch.Tensor,
                       bias: torch.Tensor | None = None, convrot_groupsize: int = 256,
                       quant_group_size: int = _INT4_GROUP_SIZE, linear_dtype: str = "int4") -> torch.Tensor:
    if linear_dtype not in {"int4", "int8"}:
        raise ValueError(f"ConvRot W4A4 linear_dtype must be 'int4' or 'int8', got {linear_dtype!r}")
    _check_group(quant_group_size)
    width, stored = x.size(-1), 2 * qweight.size(-1)
    if width != stored:
        raise ValueError(f"Input K={width} does not match qweight K={stored}")
    if width % convrot_groupsize:
        raise ValueError(f"Input K={width} not divisible by convrot_groupsize {convrot_groupsize}")
    matrix = _build_hadamard(convrot_groupsize, x.device, x.dtype)
    rotated = _rotate_activation(x.reshape(-1, width).contiguous(), matrix, convrot_groupsize)
    codes, scale = _quantize_signed_int4_rowwise_unpacked(rotated.contiguous())
    out = _linear_codes(codes, qweight, scale, wscales, bias, x.dtype)
    return out.reshape(*x.shape[:-1], qweight.size(0))
