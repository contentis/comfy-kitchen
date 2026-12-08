import os
from functools import lru_cache

import torch

from ...allocation import allocation_context
from ...tensor.w4a8_packed import _FIXED_LUT, _mma_bits, w4a8_mma_record_bytes
from .. import eager
from .._activations import apply_input_act, apply_residual, input_act_code, input_act_width
from ..eager.quantization import DTYPE_TO_CODE
from ..eager.w4a8_int8 import (
    _QUANT_ROW_ELEM_BUDGET, _decide_codebook, _dequantize_w4a8_int8_weight_from_int8,
    _quantize_w4a8_chunked, _w4a8_geometry, validate_w4a8_operands, validate_w4a8_weight_shape,
)
from . import _C, _alloc, _cuda_device_capability, _cuda_device_l2_bytes, _empty_cuda_tensor, _native, _rows, _seed, _stream, _vector
from . import rotate_int8_convrot_weight
from ._integer import _act_weight, _chunk_cols, _fused8, quantize_int8_rowwise_convrot64

_W4A8_CHUNKED = os.getenv("COMFY_KITCHEN_W4A8_CHUNKED", "1") != "0"


def _weight_buffers(weight, bits, group):
    n, k = weight.shape
    return (_alloc(weight, (n, k * bits // 8), torch.int8),
            _alloc(weight, (n, k // group), torch.float8_e4m3fn), _alloc(weight, (n,), torch.float32))


def quantize_w4a8_int8_weight(weight: torch.Tensor, group_size: int = 16, convrot_groupsize: int = 256,
                            symmetric: bool = True, scale_dtype: torch.dtype = torch.float8_e4m3fn,
                            codebook: bool = True, codebook_tensor: torch.Tensor | None = None,
                            stochastic_rounding: int = 0, bits: int = 4, scale_search: bool = True
                            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    validate_w4a8_weight_shape(weight, group_size, convrot_groupsize, bits)
    use_kernel = symmetric and scale_dtype == torch.float8_e4m3fn and (
        (bits == 4 and codebook and group_size == 16)
        or (bits == 6 and not scale_search and group_size in (16, 32, 64)))
    if use_kernel:
        n, k = weight.shape
        cb = codebook_tensor if bits == 4 else None
        if bits == 4 and cb is None:
            cb = _decide_codebook(weight, rotate_int8_convrot_weight, group_size, convrot_groupsize)
        if cb is not None:
            cb = cb.to(device=weight.device, dtype=torch.float32).contiguous()
        if (hasattr(_C, "quantize_wxa8_convrot_fused") and weight.dtype in (torch.float16, torch.bfloat16)
                and convrot_groupsize == 256 and k % 256 == 0 and k % group_size == 0):
            q, rel, channel = _weight_buffers(weight, bits, group_size)
            lut = cb if cb is not None else _empty_cuda_tensor(weight.device, torch.float32)
            if _native("quantize_wxa8_convrot_fused", weight.contiguous(), lut, q, rel.view(torch.uint8),
                       channel, bits, group_size, *_seed(stochastic_rounding), _stream(weight)):
                return q, rel, channel, None, cb
            del q, rel, channel
        if (bits == 4 and hasattr(_C, "quantize_w4a8_convrot") and k <= 16 * (47 * 1024 // 4)
                and weight.dtype in (torch.float32, torch.float16, torch.bfloat16)):
            q, rel, channel = _weight_buffers(weight, bits, group_size)
            row_step = max(1, _QUANT_ROW_ELEM_BUDGET // max(k, 1))
            for i in range(0, n, row_step):
                rows = slice(i, i + row_step)
                rotated = rotate_int8_convrot_weight(weight[rows].contiguous(), convrot_groupsize)
                step_seed = stochastic_rounding + i if stochastic_rounding > 0 else 0
                _native("quantize_w4a8_convrot", rotated, cb, q[rows], rel[rows].view(torch.uint8), channel[rows],
                        *_seed(step_seed), _stream(weight))
                del rotated
            return q, rel, channel, None, cb
        if cb is not None:
            codebook_tensor = cb
    return _quantize_w4a8_chunked(weight, rotate_int8_convrot_weight, group_size=group_size,
                                  convrot_groupsize=convrot_groupsize, symmetric=symmetric, scale_dtype=scale_dtype,
                                  codebook=codebook, codebook_override=codebook_tensor,
                                  stochastic_rounding=stochastic_rounding, bits=bits, scale_search=scale_search)


def _decode(qdata, scales, codebook, group):
    n, k, _ = _w4a8_geometry(qdata, scales, group)
    out = _alloc(qdata, (n, k), torch.int8)
    scales = scales.contiguous()
    op = "dequant_int4_grouped_to_int8"
    if scales.dtype == torch.float8_e4m3fn:
        op += "_e4m3"
        scales = scales.view(torch.uint8)
    cb = None if codebook is None else codebook.contiguous()
    _native(op, qdata.contiguous(), scales, cb, out, group, _stream(qdata))
    return out


def dequantize_w4a8_int8_weight(qdata: torch.Tensor, s_rel: torch.Tensor, s_channel: torch.Tensor,
                               codebook: torch.Tensor | None = None, correction: torch.Tensor | None = None,
                               group_size: int = 16, convrot_groupsize: int = 256,
                               output_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    validate_w4a8_operands(qdata, s_rel, s_channel, codebook, correction, group_size, convrot_groupsize)
    codes = _decode(qdata, s_rel, codebook, group_size)
    rotated = _dequantize_w4a8_int8_weight_from_int8(codes, s_channel, correction, group_size, output_dtype)
    return rotate_int8_convrot_weight(rotated.contiguous(), convrot_groupsize).to(output_dtype)


def _fast_act(x, rows, k, group):
    return rows >= 512 and _fused8(x, k, group, rows)


def _cluster(x, k, activation):
    return (x.is_cuda and activation in (None, "swiglu", "rms_norm") and k % 256 == 0 and k <= 65536
            and _cuda_device_capability(x.device.index)[0] >= 9)


def _activation_buffers(x, m, n, k, dtype):
    return (_alloc(x, (m, k), torch.int8), _alloc(x, (m, 1), torch.float32), _alloc(x, (m, n), dtype))


def _chunked(x, qdata, rel, channel, cb, bias, q, xs, out, conv, group, packed, act, weight, eps):
    m, n = out.shape
    k = q.shape[1]
    cols = (n if _cuda_device_l2_bytes(x.get_device()) < 16 << 20
            and "COMFY_KITCHEN_INT4_INT8_WEIGHT_CHUNK_N" not in os.environ else _chunk_cols(n))
    scratch = _alloc(x, (cols, k), torch.int8)
    common = qdata, rel.view(torch.uint8), cb, channel
    tail = cols, DTYPE_TO_CODE[out.dtype], _stream(x), packed
    if _fast_act(x, m, k, conv):
        q, xs = quantize_int8_rowwise_convrot64(x, conv, 0, act, weight, eps)
    elif act not in (None, "none"):
        raise RuntimeError("w4a8 chunked linear: fused input activation needs the 64-lane quantizer")
    elif hasattr(_C, "w4a8_codebook_linear_chunked"):
        used = _native("w4a8_codebook_linear_chunked", x, q, xs, *common, bias, scratch, out, conv, group, *tail)
        return used, q, xs
    else:
        _native("quantize_int8_rowwise_convrot", x, q, xs, conv, False, 0, _stream(x))
    used = _native("w4a8_codebook_gemm_chunked", q, *common, xs.flatten(), bias, scratch, out, group, *tail)
    return used, q, xs


def w4a8_int8_linear(x: torch.Tensor, qdata: torch.Tensor, s_rel: torch.Tensor, s_channel: torch.Tensor,
                     codebook: torch.Tensor | None = None, correction: torch.Tensor | None = None,
                     bias: torch.Tensor | None = None, group_size: int = 16, convrot_groupsize: int = 256,
                     out_dtype: torch.dtype = torch.bfloat16, input_act: str | None = None,
                     input_act_weight: torch.Tensor | None = None, input_act_eps: float = 0.0,
                     residual: torch.Tensor | None = None, residual_scale: torch.Tensor | None = None) -> torch.Tensor:
    chunked = _W4A8_CHUNKED and correction is None and s_rel.dtype == torch.float8_e4m3fn
    raw_k = x.shape[-1]
    if not (chunked and input_act not in (None, "none") and
            _fast_act(x, x.numel() // raw_k, raw_k // input_act_width(input_act), convrot_groupsize)):
        x = apply_input_act(x, input_act, input_act_weight, input_act_eps)
        input_act = None
    n, k, _ = validate_w4a8_operands(qdata, s_rel, s_channel, codebook, correction, group_size, convrot_groupsize)
    if x.shape[-1] != k * input_act_width(input_act):
        raise ValueError(f"Input K={x.shape[-1]} does not match qdata K={k}")
    flat = _rows(x)
    m = len(flat)
    q, xs, out = _activation_buffers(flat, m, n, k, out_dtype)
    b = None if bias is None else _vector(bias, x.device, out_dtype)
    code, stream = DTYPE_TO_CODE[out_dtype], _stream(x)
    used = False
    if chunked and m <= 8 and group_size >= 16 and group_size % 16 == 0:
        used = _native("w4a8_codebook_gemv", flat, q, xs, qdata, s_rel.view(torch.uint8), codebook, s_channel,
                       b, out, convrot_groupsize, group_size, code, stream)
    if not used:
        if chunked:
            used, q, xs = _chunked(flat, qdata, s_rel, s_channel, codebook, b, q, xs, out, convrot_groupsize,
                                   group_size, False, input_act, input_act_weight, input_act_eps)
        else:
            _native("quantize_int8_rowwise_convrot", flat, q, xs, convrot_groupsize, False, 0, stream)
    if not used:
        weight = _decode(qdata, s_rel, codebook, group_size)
        b = _empty_cuda_tensor(x.device, out_dtype) if b is None else b
        if not _native("cutlass_int8_dequant", q, weight, xs, s_channel, b, out, code, stream):
            out = eager.w4a8_int8_linear(x, qdata, s_rel, s_channel, codebook=codebook, correction=correction,
                                        bias=bias, group_size=group_size, convrot_groupsize=convrot_groupsize,
                                        out_dtype=out_dtype, input_act=input_act, input_act_weight=input_act_weight,
                                        input_act_eps=input_act_eps)
        elif correction is not None:
            sums = q.view(m, k // group_size, group_size).sum(-1, dtype=torch.int32)
            out.addmm_(sums.to(out_dtype) * xs.to(out_dtype), correction.to(out_dtype))
    return apply_residual(out.reshape(*x.shape[:-1], n), residual, residual_scale)


@lru_cache(None)
def _w4a8_fixed_decode_lut(device):
    weights = torch.tensor(_FIXED_LUT, dtype=torch.float32)
    scales = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    table = (scales[:, None] * weights).round_().clamp_(-127, 127).to(torch.int8)
    with allocation_context():
        return table.to(device)


def w4a8_packed_linear(x: torch.Tensor, qdata: torch.Tensor, s_rel: torch.Tensor, s_channel: torch.Tensor,
                       codebook: torch.Tensor | None = None, correction: torch.Tensor | None = None,
                       bias: torch.Tensor | None = None, group_size: int = 16, convrot_groupsize: int = 256,
                       out_dtype: torch.dtype = torch.bfloat16, input_act: str | None = None,
                       input_act_weight: torch.Tensor | None = None, input_act_eps: float = 0.0,
                       residual: torch.Tensor | None = None, residual_scale: torch.Tensor | None = None) -> torch.Tensor:
    if input_act == "none":
        input_act = None
    if residual is not None and residual_scale is None:
        raise ValueError("w4a8_int8_linear: residual requires residual_scale")
    n = s_channel.numel()
    k = x.shape[-1] // input_act_width(input_act)
    m = x.numel() // x.shape[-1]
    if input_act is not None:
        fusable = (_cluster(x, k, input_act) if m <= 8 else _fast_act(x, m, k, convrot_groupsize))
        if not fusable:
            x = apply_input_act(x, input_act, input_act_weight, input_act_eps)
            input_act = None
    sizes = tuple(n * k * w4a8_mma_record_bytes(bits) // 512 for bits in (4, 6))
    if (qdata.ndim != 1 or qdata.dtype != torch.int8 or n % 16 or qdata.numel() not in sizes
            or s_rel.numel() or group_size != 16 or correction is not None):
        raise ValueError("invalid MMA-packed W4A8 operands")
    flat = _rows(x)
    q, xs, out = _activation_buffers(flat, m, n, k, out_dtype)
    fused_residual = residual is not None and m <= 8 and residual.numel() == m * n and residual_scale.numel() == n
    if m <= 8:
        rotated = partial = norm = r = rs = None
        if input_act is None and not _cluster(x, k, None):
            rotated = torch.empty_like(flat)
            partial = _alloc(x, (m, k // convrot_groupsize), torch.float32)
        if input_act == "rms_norm":
            norm = _act_weight(input_act, input_act_weight, flat)
        if fused_residual:
            r = residual.reshape(m, n).to(out_dtype).contiguous()
            rs = _vector(residual_scale, x.device, out_dtype)
        b = None if bias is None else bias.float().contiguous()
        scratch = torch.zeros(m * n + n // 16, dtype=torch.int32, device=x.device)
        workspace, counters = scratch[:m * n].view(m, n), scratch[m * n:]
        lut = _w4a8_fixed_decode_lut(x.device) if _mma_bits(qdata.numel(), n, k) == 4 else None
        if not _native("w4a8_codebook_mma_linear", flat, rotated, partial, norm, float(input_act_eps),
                       input_act_code(input_act), q, qdata, lut, s_channel, xs, b, r, rs, workspace, counters, out,
                       convrot_groupsize, group_size, DTYPE_TO_CODE[out_dtype], _stream(x)):
            raise RuntimeError("MMA-packed W4A8 weight is unsupported on this device")
    else:
        b = None if bias is None else _vector(bias, x.device, out_dtype)
        if not _chunked(flat, qdata, s_rel, s_channel, codebook, b, q, xs, out, convrot_groupsize,
                        group_size, True, input_act, input_act_weight, input_act_eps)[0]:
            raise RuntimeError("Packed W4A8 prefill is unsupported by the INT8 GEMM")
    out = out.reshape(*x.shape[:-1], n)
    return out if fused_residual else apply_residual(out, residual, residual_scale)
