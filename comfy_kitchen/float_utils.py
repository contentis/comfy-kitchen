# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Floatx conversion is based on PyTorch AO, copyright Meta Platforms, Inc. and affiliates, BSD-3-Clause (see NOTICE).

import torch

F4_E2M1_MAX, F4_E2M1_EPS = 6.0, 0.5
F8_E4M3_MAX, F8_E4M3_EPS = 448.0, 0.125
F8_E5M2_MAX, F8_E5M2_EPS = 57344.0, 0.0625
E8M0_BIAS = 127


def ceil_div(a, b):
    return -(-a // b)


def roundup(x: int, multiple: int) -> int:
    return ceil_div(x, multiple) * multiple


def down_size(size):
    assert size[-1] % 2 == 0, f"{size} last dim not divisible by two"
    return (*size[:-1], size[-1] // 2)


def up_size(size):
    return (*size[:-1], size[-1] * 2)


def pack_uint4(uint8_data: torch.Tensor, hi_first: bool = True) -> torch.Tensor:
    assert uint8_data.size(-1) % 2 == 0
    first, second = uint8_data[..., ::2], uint8_data[..., 1::2]
    high, low = (first, second) if hi_first else (second, first)
    return (high << 4) | low


def unpack_uint4(uint8_data, hi_first: bool = True) -> torch.Tensor:
    assert uint8_data.is_contiguous()
    hi, lo = (uint8_data >> 4).byte(), (uint8_data & 15).byte()
    return torch.stack((hi, lo) if hi_first else (lo, hi), -1).flatten(-2)


def swap_nibbles(packed: torch.Tensor) -> torch.Tensor:
    return ((packed >> 4) | (packed << 4)).byte()


def _floatx_unpacked_to_f32(x: torch.Tensor, ebits: int, mbits: int) -> torch.Tensor:
    assert x.dtype == torch.uint8 and 1 + ebits + mbits <= 8
    mantissa = (x & ((1 << mbits) - 1)).float() / (1 << mbits)
    exponent = (x >> mbits).int() & ((1 << ebits) - 1)
    magnitude = torch.ldexp(mantissa + (exponent != 0),
        exponent.clamp_min(1) - ((1 << (ebits - 1)) - 1))
    return torch.where(x >> (ebits + mbits) != 0, -magnitude, magnitude)


def _f32_to_floatx_unpacked(x: torch.Tensor, ebits: int, mbits: int) -> torch.Tensor:
    assert x.dtype == torch.float32 and 1 + ebits + mbits <= 8
    # Round at the target mantissa precision, including the subnormal interval.
    magnitude = x.abs()
    bias = (1 << (ebits - 1)) - 1
    _, exp = torch.frexp(magnitude)
    exponent = (exp - 1).clamp_min(1 - bias)
    step_exp = exponent - mbits
    significand = torch.ldexp(magnitude, -step_exp).round().int()
    code = ((exponent + bias - 1) << mbits) + significand
    max_code = (1 << (ebits + mbits)) - 1
    code = torch.where(magnitude >= 2.0 ** (bias + 1), max_code, code.clamp(0, max_code))
    raw = magnitude.view(torch.int32)
    discard = 23 - mbits
    adjust = ((bias - 127) << 23) + (1 << (discard - 1)) - 1
    nan_bits = (raw + adjust + ((raw >> discard) & 1)) >> discard
    code = torch.where(magnitude.isnan(), nan_bits, code)
    return (code | (x.signbit().int() << (ebits + mbits))).byte()


def fp4_x2_to_f32(a, hi_first: bool = True):
    return _floatx_unpacked_to_f32(unpack_uint4(a, hi_first), 2, 1)


def to_blocked(input_matrix, flatten: bool = True) -> torch.Tensor:
    rows, cols = input_matrix.shape
    nr, nc = ceil_div(rows, 128), ceil_div(cols, 4)
    shape = (128 * nr, 4 * nc)
    if input_matrix.shape != shape:
        padded = input_matrix.new_zeros(shape)
        padded[:rows, :cols] = input_matrix
        input_matrix = padded
    blocked = input_matrix.view(nr, 4, 32, nc, 4).permute(0, 3, 2, 1, 4)
    return blocked.reshape(-1) if flatten else blocked.reshape(shape)


def from_blocked(blocked_matrix, num_rows: int, num_cols: int) -> torch.Tensor:
    nr, nc = ceil_div(num_rows, 128), ceil_div(num_cols, 4)
    matrix = blocked_matrix.reshape(nr, nc, 32, 4, 4).permute(0, 3, 2, 1, 4)
    return matrix.reshape(nr * 128, nc * 4)[:num_rows, :num_cols]


def f32_to_e8m0(x: torch.Tensor) -> torch.Tensor:
    assert x.dtype == torch.float32, "Input must be float32"
    bits = x.view(torch.int32)
    return (((bits >> 23) & 255) + ((bits >> 22) & 1)).clamp_max(255).byte()


def e8m0_to_f32(x: torch.Tensor) -> torch.Tensor:
    assert x.dtype == torch.uint8, "Input must be uint8"
    return (x.int() << 23).view(torch.float32)
