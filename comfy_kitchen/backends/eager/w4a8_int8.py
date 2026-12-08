# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from torch.nn.functional import linear

from ...tensor.w4a8_packed import _FIXED_LUT, _pack_codes, _unpack_codes, unpack_w4a8_mma_weight
from .._activations import apply_input_act, apply_residual
from .quantization import _seeded_uniform, int8_linear, rotate_int8_convrot_weight

_QUANT_ROW_ELEM_BUDGET = 1 << 22
_KURTOSIS_SAMPLE = 1 << 19
_CODEBOOK_SAMPLE_ELEMS = 1 << 22


def _check_six_bit_layout(k, group_size):
    if k % 32 or group_size < 16 or group_size % 16:
        raise ValueError("6-bit storage needs K divisible by 32 and group_size a multiple of 16, "
                         f"got K={k}, group_size={group_size}")


def _w4a8_geometry(qdata: torch.Tensor, s_rel: torch.Tensor, group_size: int) -> tuple[int, int, int]:
    n, cols = qdata.shape
    k = s_rel.size(1) * group_size
    bits, remainder = divmod(cols * 8, max(k, 1))
    if k <= 0 or remainder or bits not in (4, 6):
        raise ValueError(f"packed row width {cols} does not match K={k} at 4 or 6 bits")
    if bits == 6:
        _check_six_bit_layout(k, group_size)
    return n, k, bits


def _valid_group(size):
    return size >= 4 and (16 % size == 0 or size % 16 == 0)


def validate_w4a8_weight_shape(weight: torch.Tensor, group_size: int,
                               convrot_groupsize: int, bits: int = 4) -> None:
    if weight.ndim != 2:
        raise ValueError(f"W4A8 weight must be 2D, got shape {tuple(weight.shape)}")
    if bits not in (4, 6):
        raise ValueError(f"bits must be 4 or 6, got {bits}")
    k = weight.size(1)
    if bits == 6:
        _check_six_bit_layout(k, group_size)
    if k % 16 or k % group_size or k % convrot_groupsize or not _valid_group(group_size):
        raise ValueError(f"K={k} must be divisible by 16, group_size={group_size}, and "
                         f"convrot_groupsize={convrot_groupsize}; group_size must be >=4 "
                         "and divide 16 or be a multiple of 16")


def validate_w4a8_operands(qdata: torch.Tensor, s_rel: torch.Tensor, s_channel: torch.Tensor,
                          codebook: torch.Tensor | None, correction: torch.Tensor | None,
                          group_size: int, convrot_groupsize: int) -> tuple[int, int, int]:
    if qdata.ndim != 2 or qdata.dtype != torch.int8:
        raise ValueError("packed weight must be a 2D int8 tensor")
    if s_rel.ndim != 2:
        raise ValueError("s_rel must be 2D [N, K/group_size]")
    if not _valid_group(group_size):
        raise ValueError(f"group_size={group_size} must be >=4 and divide 16 or be a multiple of 16")
    n, k, bits = _w4a8_geometry(qdata, s_rel, group_size)
    if bits == 6 and (codebook is not None or correction is not None):
        raise ValueError("6-bit storage is uniform and symmetric: no codebook or correction")
    if k % 16 or k % convrot_groupsize:
        raise ValueError(f"K={k} must be divisible by 16 and convrot_groupsize={convrot_groupsize}")
    groups = k // group_size
    for name, value, shape in (("s_rel", s_rel, (n, groups)), ("s_channel", s_channel, (n,)),
                               ("correction", correction, (groups, n)), ("codebook", codebook, (16,))):
        if value is not None and value.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")
    return n, k, bits


def _sample(values, cap):
    values = values.flatten()
    if values.numel() <= cap:
        return values.float()
    generator = torch.Generator(device=values.device).manual_seed(0)
    indices = torch.randint(values.numel(), (cap,), device=values.device, generator=generator)
    return values[indices].float()


def _nearest(levels, targets, seed=0):
    position = torch.searchsorted(levels, targets.contiguous())
    limit = levels.size(-1) - 1
    lower = (position - 1).clamp_(0, limit - bool(seed > 0))
    upper = lower + 1 if seed > 0 else position.clamp_max_(limit)
    if levels.ndim == 1:
        low, high = levels[lower], levels[upper]
    else:
        low, high = levels.gather(-1, lower), levels.gather(-1, upper)
    if seed > 0:
        pivot = _seeded_uniform(targets, int(seed)).mul_(high - low).add_(low)
        return torch.where(targets > pivot, upper, lower).int()
    return torch.where((targets - high).abs_() < (targets - low).abs_(), upper, lower).int()


def _fit_codebook(normalized, levels=16, iterations=25, sample_size=300000):
    samples = _sample(normalized, sample_size)
    table = torch.quantile(samples, torch.linspace(0, 1, levels, device=samples.device))
    for _ in range(iterations):
        assignment = (samples[:, None] - table).abs_().argmin(-1)
        means = []
        for index, value in enumerate(table):
            assigned = samples[assignment == index]
            means.append(assigned.mean() if assigned.numel() else value)
        table = torch.stack(means)
    return table


def _decide_codebook(weight: torch.Tensor, rotate_fn, group_size: int,
                     convrot_groupsize: int) -> torch.Tensor:
    rows, width = weight.shape
    max_rows = max(1, _CODEBOOK_SAMPLE_ELEMS // max(width, 1))
    if rows > max_rows:
        sample = weight.index_select(0, torch.linspace(0, rows - 1, max_rows, device=weight.device).long())
    else:
        sample = weight
    groups = rotate_fn(sample.contiguous(), convrot_groupsize).float().reshape(
        sample.size(0), width // group_size, group_size)
    normalized = groups / groups.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    values = _sample(normalized.detach(), _KURTOSIS_SAMPLE)
    kurtosis = ((values - values.mean()) / (values.std() + 1e-9)).pow(4).mean() - 3
    if kurtosis.item() <= -0.1:
        return weight.new_tensor(_FIXED_LUT, dtype=torch.float32)
    return _fit_codebook(normalized)


def _assign_decoded(table, relative, normalized, seed=0):
    levels = (relative.float()[..., None] * table).round_().clamp_(-127, 127)
    return levels, _nearest(levels.flatten(0, 1), normalized.flatten(0, 1), seed).reshape_as(normalized)


def _search_relative(table, relative, target, seed):
    if relative.dtype == torch.float8_e4m3fn:
        raw = relative.view(torch.uint8)
        candidates = ((raw - 1).clamp_min(1).view(relative.dtype).float(),
                      (raw + 1).clamp_max(126).view(relative.dtype).float())
    else:
        candidates = (relative * .97, relative * 1.03)
    best = relative.float()
    grid, indices = _assign_decoded(table, best, target)
    error = (grid.gather(-1, indices.long()) - target).square_().sum(-1)
    for candidate in candidates:
        grid, codes = _assign_decoded(table, candidate, target)
        score = (grid.gather(-1, codes.long()) - target).square_().sum(-1)
        better = score < error
        error = torch.where(better, score, error)
        best = torch.where(better, candidate, best)
        indices = torch.where(better[..., None], codes, indices)
    stored = best.to(relative.dtype)
    if seed > 0:
        _, indices = _assign_decoded(table, stored, target, seed)
    return stored, indices


def _round_grid(values, seed):
    return (values + _seeded_uniform(values, int(seed))).floor_() if seed > 0 else values.round()


def _quantize_block(weight, size, symmetric, scale_dtype, table, seed, bits, scale_search):
    if scale_dtype not in (torch.float32, torch.float8_e4m3fn):
        raise ValueError(f"scale_dtype must be float32 or float8_e4m3fn, got {scale_dtype}")
    n, k = weight.shape
    w = weight.float().reshape(n, k // size, size)
    correction = None
    grid = table
    if bits == 6:
        grid = torch.arange(-31, 32, dtype=torch.float32, device=w.device)
    if grid is not None:
        # Fit a per-group scale in the source space, then select codes on the decoded INT8 grid.
        scale = (w.abs().amax(-1, keepdim=True) / (31 if bits == 6 else 1)).clamp_min_(1e-8)
        for iteration in range(3):
            normalized = w / scale
            indices = ((normalized.round_().clamp_(-31, 31) + 31).int() if bits == 6
                       else _nearest(grid, normalized))
            fitted = grid[indices]
            if iteration < 2:
                scale = ((w * fitted).sum(-1, keepdim=True) /
                         fitted.square().sum(-1, keepdim=True).clamp_min_(1e-8)).clamp_min_(1e-8)
        shifted = fitted * scale
    elif symmetric:
        scale = (w.abs().amax(-1, keepdim=True) / 7).clamp_min_(1e-8)
        signed = _round_grid(w / scale, seed).clamp_(-8, 7).int()
        codes = signed + 8
        shifted = signed * scale
    else:
        floor = w.amin(-1, keepdim=True)
        scale = ((w.amax(-1, keepdim=True) - floor) / 15).clamp_min_(1e-8)
        codes = _round_grid((w - floor) / scale, seed).clamp_(0, 15).int()
        shifted = (codes - 8) * scale
        correction = (8 * scale + floor).squeeze(-1).T.contiguous().to(weight.dtype)

    channel = (shifted.abs().amax(dim=(1, 2)) / 127).clamp_min_(1e-8)
    relative = (scale.squeeze(-1) / channel[:, None]).to(scale_dtype).contiguous()
    if grid is not None:
        target = w / channel[:, None, None]
        if bits == 6 and scale_search:
            relative, codes = _search_relative(grid, relative, target, seed)
        else:
            _, codes = _assign_decoded(grid, relative, target, seed)
        if bits == 6:
            codes.add_(1)
    return _pack_codes(codes.reshape(n, k), bits), relative, channel, correction, table


def _quantize_w4a8_chunked(weight: torch.Tensor, rotate_fn, group_size: int, convrot_groupsize: int,
                           symmetric: bool, scale_dtype: torch.dtype, codebook: bool,
                           codebook_override: torch.Tensor | None = None, stochastic_rounding: int = 0,
                           bits: int = 4, scale_search: bool = True):
    n, k = weight.shape
    rows_per_chunk = max(1, _QUANT_ROW_ELEM_BUDGET // max(k, 1))
    if bits == 6 and not symmetric:
        raise ValueError("6-bit storage is symmetric only")
    table = None
    if bits == 4 and symmetric and codebook:
        table = (_decide_codebook(weight, rotate_fn, group_size, convrot_groupsize) if codebook_override is None
                 else codebook_override.to(device=weight.device, dtype=torch.float32))

    def encode(start):
        source = weight[start:start + rows_per_chunk].contiguous()
        seed = int(stochastic_rounding) + start if stochastic_rounding > 0 else 0
        return _quantize_block(rotate_fn(source, convrot_groupsize), group_size,
                               symmetric, scale_dtype, table, seed, bits, scale_search)

    if n <= rows_per_chunk:
        return encode(0)
    packed, relative, channels, corrections, _ = zip(*(encode(i) for i in range(0, n, rows_per_chunk)))
    return (torch.cat(packed), torch.cat(relative), torch.cat(channels),
            None if corrections[0] is None else torch.cat(corrections, dim=1), table)


def quantize_w4a8_int8_weight(weight: torch.Tensor, group_size: int = 16, convrot_groupsize: int = 256,
                             symmetric: bool = True, scale_dtype: torch.dtype = torch.float8_e4m3fn,
                             codebook: bool = True, codebook_tensor: torch.Tensor | None = None,
                             stochastic_rounding: int = 0, bits: int = 4, scale_search: bool = True
                             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    validate_w4a8_weight_shape(weight, group_size, convrot_groupsize, bits)
    return _quantize_w4a8_chunked(weight, rotate_int8_convrot_weight, group_size, convrot_groupsize,
                                  symmetric, scale_dtype, codebook, codebook_tensor,
                                  stochastic_rounding, bits, scale_search)


def _dequant_int4_grouped_to_int8(qdata, s_rel, codebook, group_size):
    n, k, bits = _w4a8_geometry(qdata, s_rel, group_size)
    codes = _unpack_codes(qdata, k, bits)
    levels = (codes.float() - (1 << (bits - 1)) if codebook is None
              else codebook.to(device=qdata.device, dtype=torch.float32)[codes])
    grid = levels.reshape(n, k // group_size, group_size) * s_rel.float()[..., None]
    return grid.reshape(n, k).round_().clamp_(-127, 127).to(torch.int8)


def _dequantize_w4a8_int8_weight_from_int8(int8_weight: torch.Tensor, s_channel: torch.Tensor,
                                         correction: torch.Tensor | None, group_size: int,
                                         output_dtype: torch.dtype) -> torch.Tensor:
    n, width = int8_weight.shape
    out = int8_weight.float().reshape(n, width // group_size, group_size) * s_channel.float().reshape(n, 1, 1)
    if correction is not None:
        out = out + correction.T.float()[..., None]
    return out.reshape(n, width).to(output_dtype)


def _restore_weight(codes, s_channel, correction, group_size, convrot_groupsize, dtype):
    rotated = _dequantize_w4a8_int8_weight_from_int8(codes, s_channel, correction, group_size, dtype)
    return rotate_int8_convrot_weight(rotated, convrot_groupsize).to(dtype)


def dequantize_w4a8_int8_weight(qdata: torch.Tensor, s_rel: torch.Tensor, s_channel: torch.Tensor,
                               codebook: torch.Tensor | None = None, correction: torch.Tensor | None = None,
                               group_size: int = 16, convrot_groupsize: int = 256,
                               output_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    validate_w4a8_operands(qdata, s_rel, s_channel, codebook, correction, group_size, convrot_groupsize)
    codes = _dequant_int4_grouped_to_int8(qdata, s_rel, codebook, group_size)
    return _restore_weight(codes, s_channel, correction, group_size, convrot_groupsize, output_dtype)


def w4a8_int8_linear(x: torch.Tensor, qdata: torch.Tensor, s_rel: torch.Tensor, s_channel: torch.Tensor,
                     codebook: torch.Tensor | None = None, correction: torch.Tensor | None = None,
                     bias: torch.Tensor | None = None, group_size: int = 16, convrot_groupsize: int = 256,
                     out_dtype: torch.dtype = torch.bfloat16, input_act: str | None = None,
                     input_act_weight: torch.Tensor | None = None, input_act_eps: float = 0.,
                     residual: torch.Tensor | None = None, residual_scale: torch.Tensor | None = None) -> torch.Tensor:
    x = apply_input_act(x, input_act, input_act_weight, input_act_eps)
    _, width, _ = validate_w4a8_operands(qdata, s_rel, s_channel, codebook, correction, group_size, convrot_groupsize)
    if x.size(-1) != width:
        raise ValueError(f"Input K={x.size(-1)} does not match qdata K={width}")
    codes = _dequant_int4_grouped_to_int8(qdata, s_rel, codebook, group_size)
    if correction is None:
        result = int8_linear(x, codes, s_channel, bias, out_dtype, True, convrot_groupsize)
    else:
        weight = _restore_weight(codes, s_channel, correction, group_size, convrot_groupsize, x.dtype)
        result = linear(x, weight, bias).to(out_dtype)
    return apply_residual(result, residual, residual_scale)


def w4a8_packed_linear(x: torch.Tensor, qdata: torch.Tensor, s_rel: torch.Tensor, s_channel: torch.Tensor,
                       codebook: torch.Tensor | None = None, correction: torch.Tensor | None = None,
                       bias: torch.Tensor | None = None, group_size: int = 16, convrot_groupsize: int = 256,
                       out_dtype: torch.dtype = torch.bfloat16, input_act: str | None = None,
                       input_act_weight: torch.Tensor | None = None, input_act_eps: float = 0.,
                       residual: torch.Tensor | None = None, residual_scale: torch.Tensor | None = None) -> torch.Tensor:
    x = apply_input_act(x, input_act, input_act_weight, input_act_eps)
    codes, relative = unpack_w4a8_mma_weight(qdata, s_channel.numel(), x.size(-1))
    return w4a8_int8_linear(x, codes, relative, s_channel, codebook, correction, bias,
                            group_size, convrot_groupsize, out_dtype,
                            residual=residual, residual_scale=residual_scale)
