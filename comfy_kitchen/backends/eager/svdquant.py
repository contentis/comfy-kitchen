# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
from torch.nn.functional import pad

from ...float_utils import pack_uint4, roundup, unpack_uint4

_INT4_GROUP_SIZE = 64
_INT4_MAX = 7
_GELU_UNSIGNED_SHIFT = 0.171875


def _pack_int4_row_major(values: torch.Tensor) -> torch.Tensor:
    width = values.size(-1)
    if width % 2:
        raise ValueError(f"last dim must be even, got {width}")
    return pack_uint4(values.byte() & 15, False).view(torch.int8)


def _unpack_uint4_row_major(packed: torch.Tensor) -> torch.Tensor:
    return unpack_uint4(packed.contiguous().byte(), False).to(torch.int8)


def _unpack_int4_row_major(packed: torch.Tensor) -> torch.Tensor:
    codes = _unpack_uint4_row_major(packed)
    return (codes ^ 8) - 8


def _canonical_weight(packed):
    if packed.ndim != 4:
        return packed
    tiles, groups, quads, quad_bytes = packed.shape
    if quads != 32:
        raise ValueError(f"unexpected tile-packed N quads: {quads}")
    if quad_bytes != 128:
        raise ValueError(f"unexpected tile-packed byte axis: {quad_bytes}")
    return packed.unflatten(-1, (4, 32)).permute(0, 2, 3, 1, 4).reshape(tiles * 128, groups * 32)


def quantize_svdquant_w4a4(x: torch.Tensor, smooth: torch.Tensor, lora_down: torch.Tensor,
                          pad_size: int = 256, act_unsigned: bool = False,
                          lora_x: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim != 2:
        raise ValueError(f"expected 2D input, got shape {tuple(x.shape)}")
    rows, width = x.shape
    lora_down.shape[1]
    if width % _INT4_GROUP_SIZE:
        raise ValueError(f"K={width} not divisible by group_size={_INT4_GROUP_SIZE}")
    padded = roundup(rows, pad_size)
    # LoRA uses the source activation before smoothing or unsigned shifting.
    lora = (x if lora_x is None else lora_x).float() @ lora_down.float()
    groups = (x / smooth).view(rows, width // _INT4_GROUP_SIZE, _INT4_GROUP_SIZE)
    low, high = (0, 15) if act_unsigned else (-7, 7)
    scales = groups.abs().amax(dim=-1).clamp_min(1e-10) / high
    codes = (groups / scales[..., None]).round_().clamp_(low, high).flatten(1)
    packed = _pack_int4_row_major(codes.to(torch.int8))
    if padded > rows:
        padding = (0, 0, 0, padded - rows)
        packed, scales, lora = (pad(t, padding) for t in (packed, scales, lora))
    return packed, scales.T.contiguous().to(x.dtype), lora


def scaled_mm_svdquant_w4a4(act: torch.Tensor, wgt: torch.Tensor, ascales: torch.Tensor,
                           wscales: torch.Tensor, lora_act_in: torch.Tensor, lora_up: torch.Tensor,
                           bias: torch.Tensor | None = None, act_unsigned: bool = False) -> torch.Tensor:
    wgt = _canonical_weight(wgt)
    if wscales.ndim == 3:
        wscales = wscales.transpose(0, 1).reshape(wscales.size(1), wscales.size(0) * 128)
    if lora_up.ndim == 3:
        lora_up = lora_up.transpose(1, 2).reshape(lora_up.size(0) * 128, lora_up.size(1))
    rows, half_width = act.shape
    n = wgt.size(0)
    width = 2 * half_width
    g = _INT4_GROUP_SIZE

    def decode(packed, scales, count, unsigned=False):
        unpack = _unpack_uint4_row_major if unsigned else _unpack_int4_row_major
        grouped = unpack(packed).to(wscales.dtype).reshape(count, width // g, g)
        return (grouped * scales.T[..., None]).reshape(count, width)

    output = decode(act, ascales, rows, act_unsigned) @ decode(wgt, wscales, n).T
    output = output + (lora_act_in.float() @ lora_up.float().T).to(output.dtype)
    return output if bias is None else output + bias
