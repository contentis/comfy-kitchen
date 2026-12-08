import os
from functools import lru_cache

import torch

from ...float_utils import roundup
from ...tensor.int8_utils import _build_hadamard, _rotate_activation, _rotate_weight
from .. import eager
from .._activations import apply_input_act, apply_residual, input_act_code, input_act_width
from ..eager.quantization import DTYPE_CODE_TO_DTYPE, DTYPE_TO_CODE
from ..eager.svdquant import _INT4_GROUP_SIZE
from . import (
    _C, _aligned16, _alloc, _cuda_device_capability, _cuda_device_is_turing,
    _cuda_device_multiprocessor_count, _cuda_device_should_use_turing_kernels, _empty_cuda_tensor,
    _native, _row_quant, _rows, _seed, _stream, _vector, dequantize_int8_simple,
    get_cublas_workspace, prepare_int4_weight_for_int8_linear, quantize_int4_rowwise,
    quantize_int4_rowwise_convrot64, quantize_int8_rowwise,
)

_DISABLE_CUTLASS_INT8 = os.getenv("COMFY_KITCHEN_DISABLE_CUTLASS", "0") == "1"
_FORCE_INT4_INT8_FALLBACK = os.getenv("COMFY_KITCHEN_FORCE_INT4_INT8_FALLBACK", "0") == "1"
_INT4_INT8_WEIGHT_CHUNK_N = max(1, int(os.getenv("COMFY_KITCHEN_INT4_INT8_WEIGHT_CHUNK_N", "4096")))


@lru_cache(None)
def _shared_limit(index):
    props = torch.cuda.get_device_properties(index)
    base = props.shared_memory_per_block
    return base if _cuda_device_is_turing(index) else getattr(props, "shared_memory_per_block_optin", base)


def _shared8(m, k):
    threads = (512 if m == 1 else 64 if k == 256 else 128 if k <= 3072 else
               256 if k <= 6144 else 512 if k < 12288 else 1024)
    return 4 * (k + threads * 8)


def _fits4(x, group):
    m, k = x.shape
    if group in (16, 64):
        scratch = 8 * (512 if k > 4096 else 128)
    elif m == 1:
        scratch = 8 * 512
    elif k <= 4096:
        scratch = 8 * 256
    else:
        scratch = 4 * 640 if k == 15360 else 8 * 1024
    return not x.is_cuda or (k + scratch) * x.element_size() < _shared_limit(x.get_device())


def _fused8(x, k, group, rows=None):
    if rows is None:
        rows = len(x)
    return group == 256 and 256 <= k <= 16384 and k % 256 == 0 and (
        not x.is_cuda or _shared8(rows, k) < _shared_limit(x.get_device())
    )


def _basic_convrot8(x, k, group):
    return group == 256 and k % group == 0 and k <= 16384 and (k <= 5120 or k >= 8192) and (
        not x.is_cuda or _shared8(len(x), k) < _shared_limit(x.get_device())
    )


def _rotate(x, group, activation=False):
    h = _build_hadamard(group, device=x.device, dtype=x.dtype)
    return (_rotate_activation if activation else _rotate_weight)(x, h, group)


def _act_weight(activation, weight, x):
    if activation == "rms_norm" and weight is not None:
        return weight.to(device=x.device, dtype=x.dtype).contiguous()
    return _empty_cuda_tensor(x.device, x.dtype)


def quantize_int8_rowwise_convrot64(weight_2d: torch.Tensor, group_size: int,
                                    stochastic_rounding: int | None = 0, input_act: str | None = None,
                                    input_act_weight: torch.Tensor | None = None,
                                    input_act_eps: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    stochastic, seed = _seed(stochastic_rounding)
    params = group_size, stochastic, input_act_code(input_act), seed, _act_weight(input_act, input_act_weight, weight_2d), float(input_act_eps)
    return _row_quant("quantize_int8_rowwise_convrot64", weight_2d, weight_2d.shape[-1] // input_act_width(input_act), params)


def quantize_int8_rowwise_convrot(x_2d: torch.Tensor, group_size: int,
                                 stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return _row_quant("quantize_int8_rowwise_convrot", x_2d, x_2d.shape[-1], (group_size, *_seed(stochastic_rounding)))


def quantize_int8_convrot_staged(weight_2d: torch.Tensor, group_size: int,
                                stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = weight_2d.shape
    partial = _alloc(weight_2d, (n, k // group_size), torch.float32)
    q = _alloc(weight_2d, (n, k), torch.int8)
    scales = _alloc(weight_2d, (n, 1), torch.float32)
    _native("quantize_int8_convrot_staged", weight_2d, torch.empty_like(weight_2d), partial, q, scales,
            group_size, *_seed(stochastic_rounding), _stream(weight_2d))
    return q, scales


def quantize_int8_convrot_weight(weight: torch.Tensor, group_size: int,
                                 stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.ndim != 2:
        raise ValueError("ConvRot INT8 weight quantization expects a 2D weight tensor")
    weight = weight.contiguous()
    k = weight.shape[1]
    if _fused8(weight, k, group_size):
        return quantize_int8_rowwise_convrot64(weight, group_size, stochastic_rounding)
    staged = group_size == 256 and k % group_size == 0
    if staged and 1024 <= k < 8192:
        return quantize_int8_convrot_staged(weight, group_size, stochastic_rounding)
    if _basic_convrot8(weight, k, group_size):
        return quantize_int8_rowwise_convrot(weight, group_size, stochastic_rounding)
    if staged:
        return quantize_int8_convrot_staged(weight, group_size, stochastic_rounding)
    return quantize_int8_rowwise(_rotate(weight, group_size), stochastic_rounding)


def dequantize_int8_convrot_weight(q: torch.Tensor, scale: torch.Tensor, group_size: int) -> torch.Tensor:
    return dequantize_int8_convrot_weight_dtype(q, scale, group_size, DTYPE_TO_CODE[torch.float32])


def dequantize_int8_convrot_weight_dtype(q: torch.Tensor, scale: torch.Tensor, group_size: int,
                                        output_dtype_code: int) -> torch.Tensor:
    if q.ndim != 2:
        raise ValueError("ConvRot INT8 weight dequantization expects a 2D q tensor")
    out_dtype = DTYPE_CODE_TO_DTYPE[output_dtype_code]
    k = q.shape[1]
    if group_size not in (64, 256) or k % group_size or k > 16384:
        return _rotate(dequantize_int8_simple(q, scale), group_size).to(out_dtype)
    out = _alloc(q, q.shape, out_dtype)
    _native("dequantize_int8_convrot_weight", q.contiguous(), _scale(scale, q), out, group_size, _stream(q))
    return out


def _check_int4_group(group):
    if group != _INT4_GROUP_SIZE:
        raise ValueError(f"int4 MMA kernel requires quant_group_size {_INT4_GROUP_SIZE}")


def _rot4(x, group, seed=0, activation=False):
    if group in (16, 64, 256) and hasattr(_C, "quantize_int4_rowwise_convrot64") and _fits4(x, group):
        return quantize_int4_rowwise_convrot64(x, group, seed)
    return quantize_int4_rowwise(_rotate(x, group, activation), seed)


def quantize_convrot_w4a4_weight(weight: torch.Tensor, convrot_groupsize: int = 256,
                                 quant_group_size: int = _INT4_GROUP_SIZE,
                                 stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    _check_int4_group(quant_group_size)
    if weight.ndim != 2:
        raise ValueError(f"ConvRot W4A4 expects a 2D tensor, got shape {tuple(weight.shape)}")
    k = weight.shape[-1]
    if k % convrot_groupsize:
        raise ValueError(f"in_features {k} not divisible by convrot_groupsize {convrot_groupsize}")
    q, s = _rot4(weight.contiguous(), convrot_groupsize, stochastic_rounding)
    return q, s.flatten()


def dequantize_convrot_w4a4_weight(qdata: torch.Tensor, scales: torch.Tensor, convrot_groupsize: int = 256,
                                   quant_group_size: int = _INT4_GROUP_SIZE,
                                   output_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    _check_int4_group(quant_group_size)
    if qdata.ndim != 2:
        raise ValueError(f"ConvRot W4A4 dequant expects 2D qdata, got shape {tuple(qdata.shape)}")
    n, half_k = qdata.shape
    k = half_k * 2
    if k % convrot_groupsize:
        raise ValueError(f"in_features {k} not divisible by convrot_groupsize {convrot_groupsize}")
    if convrot_groupsize not in (16, 64, 256) or not hasattr(_C, "dequantize_int4_convrot64"):
        return eager.dequantize_convrot_w4a4_weight(qdata, scales, convrot_groupsize, quant_group_size, output_dtype)
    out = _alloc(qdata, (n, k), output_dtype)
    _native("dequantize_int4_convrot64", qdata.contiguous(), _scale(scales, qdata), out, convrot_groupsize, _stream(qdata))
    return out


def _scale(value, like):
    return value.to(like.device, torch.float32).reshape(-1).contiguous()


class _IntGemm:
    def __init__(self, x, weight, ws, bias, dtype, n=None):
        self.x, self.w = x, weight
        self.m, self.k = x.shape
        self.n = len(weight) if n is None else n
        self.out = _alloc(x, (self.m, self.n), dtype)
        self.stream = _stream(x)
        self.device = x.device
        self.dtype = dtype
        self.code = DTYPE_TO_CODE[dtype]
        self.ws = _scale(ws, x)
        self.bias = _vector(bias, x.device, dtype)

    def cutlass(self, op, xs, ws=None, bias=None, extra=()):
        return _native(op, self.x, self.w, xs, self.ws if ws is None else ws,
                       self.bias if bias is None else bias, *extra, self.out, self.code, self.stream)

    def gemv(self, xs, residual=None, residual_scale=None):
        _native("int8_gemv_dequant", self.x, self.w, xs, self.ws, self.bias, self.out, self.code,
                self.stream, residual=residual, residual_scale=residual_scale)
        return self.out

    def cublas(self, xs):
        a, b = self.x, self.w
        padded_n = self.n
        if _cuda_device_is_turing(a.get_device()):
            padded_n = roundup(self.n, 32)
            extra = roundup(self.k, 16) - self.k
            a = torch.nn.functional.pad(a, (0, extra)) if extra else a
            if extra or padded_n != self.n:
                b = torch.nn.functional.pad(b, (0, extra, 0, padded_n - self.n))
        acc = _alloc(a, (self.m, padded_n), torch.int32)
        _native("cublas_gemm_int8", a, b, acc, get_cublas_workspace(), self.stream)
        _native("dequantize_int8_linear", acc[:, :self.n].contiguous(), xs, self.ws, self.bias, self.out,
                self.code, self.stream)
        return self.out

    def int8(self, xs, residual=None, residual_scale=None):
        index = self.x.get_device()
        if (self.m <= 128 or self.n >= 2 * self.k) and _cuda_device_should_use_turing_kernels(index):
            if hasattr(_C, "cutlass_turing_int8_dequant") and self.cutlass("cutlass_turing_int8_dequant", xs.flatten()):
                return self.out, False
        if not _DISABLE_CUTLASS_INT8 and _cuda_device_capability(index)[0] >= 8:
            ws = self.ws.expand(self.n).contiguous() if self.ws.numel() != self.n else self.ws
            if residual is not None and _aligned16(residual) and self.cutlass(
                    "cutlass_int8_dequant_residual", xs, ws=ws, extra=(residual_scale, residual)):
                return self.out, True
            if self.cutlass("cutlass_int8_dequant", xs, ws=ws):
                return self.out, False
        return self.cublas(xs), False


def int8_gemv_dequant(x_qdata: torch.Tensor, weight: torch.Tensor, x_scale: torch.Tensor,
                      weight_scale: torch.Tensor, bias: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    return _IntGemm(x_qdata, weight, weight_scale, bias, out_dtype).gemv(x_scale)


def _chunk_cols(n):
    return n if n <= 2560 else min(n, _INT4_INT8_WEIGHT_CHUNK_N)


def _packed_gemm(a, w, xs, ws, bias, dtype, convert_turing=False):
    expanded = convert_turing and _cuda_device_is_turing(a.get_device())
    gemv = not expanded and len(a) <= 8 and hasattr(_C, "int4_weight_int8_act_gemv_dequant")
    route = "INT4 fallback" if expanded else "packed INT4 weight GEMV" if gemv else "chunked INT4 weight GEMM"
    xs, ws = _scale(xs, a), _scale(ws, a)
    for name, count, value in (("x_scale", len(a), xs), ("weight_scale", len(w), ws)):
        if value.numel() != count:
            raise ValueError(f"{route} {name} must have {count} values, got {value.numel()}")
    xs = xs.view(-1, 1)
    if expanded:
        run = _IntGemm(a, prepare_int4_weight_for_int8_linear(w), ws, bias, dtype)
        if len(a) == 1 and run.k % 4 == 0 and hasattr(_C, "int8_gemv_dequant"):
            return run.gemv(xs)
        return run.int8(xs)[0]
    run = _IntGemm(a, w, ws, bias, dtype)
    if gemv:
        _native("int4_weight_int8_act_gemv_dequant", a, w.contiguous(), xs, run.ws, run.bias,
                run.out, run.code, run.stream)
    else:
        if not a.is_contiguous() or not w.is_contiguous():
            raise ValueError("chunked INT4 weight GEMM expects contiguous activation and weight tensors")
        cols = _chunk_cols(run.n)
        wbuf = _alloc(a, (cols, run.k), torch.int8)
        accum = _alloc(a, (run.m, cols), torch.int32)
        _native("int4_weight_int8_act_gemm_dequant_chunked", a, w, xs, run.ws, run.bias,
                run.out, wbuf, accum, get_cublas_workspace(), cols,
                not _cuda_device_is_turing(a.get_device()), run.code, run.stream)
    return run.out


def _native_int4(x):
    return x.is_cuda and not _FORCE_INT4_INT8_FALLBACK and _cuda_device_capability(x.get_device())[0] == 8


def _turing_int4(x):
    return (x.is_cuda and not _FORCE_INT4_INT8_FALLBACK and len(x) > 8
            and _cuda_device_should_use_turing_kernels(x.get_device()) and hasattr(_C, "cutlass_turing_int4_dequant"))


def int4_linear(x_qdata: torch.Tensor, weight: torch.Tensor, x_scale: torch.Tensor, weight_scale: torch.Tensor,
                bias: torch.Tensor | None = None, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    if x_qdata.ndim != 2 or weight.ndim != 2:
        raise ValueError("INT4 linear expects 2D activation and weight tensors")
    if x_qdata.shape[1] != weight.shape[1]:
        raise ValueError("INT4 linear activation/weight K dimensions do not match")
    a, w = x_qdata.contiguous(), weight.contiguous()
    m, half_k = a.shape
    n, k = len(w), 2 * half_k
    xs, ws = _scale(x_scale, a), _scale(weight_scale, a)
    for name, count, value in (("x_scale", m, xs), ("weight_scale", n, ws)):
        if value.numel() != count:
            raise ValueError(f"INT4 {name} must have {count} values, got {value.numel()}")
    run = _IntGemm(a, w, ws, bias, out_dtype)
    if _turing_int4(a):
        turing_bias = _vector(bias if bias is None else run.bias, a.device, torch.float32)
        if run.cutlass("cutlass_turing_int4_dequant", xs, bias=turing_bias):
            return run.out
    if not _native_int4(a):
        return _packed_gemm(prepare_int4_weight_for_int8_linear(a), w, xs, ws, bias, out_dtype)
    tile = max(32, 1 << (m - 1).bit_length())
    limit = (1048576 if k <= 1024 else 786432) * _cuda_device_multiprocessor_count(a.get_device()) // 142
    legacy = n < 32768 and (tile * n < limit or (k > 1024 and tile * n == limit and 128 <= m == tile < 512))
    if not (_DISABLE_CUTLASS_INT8 or legacy or not hasattr(_C, "cutlass_int4_dequant")):
        if run.cutlass("cutlass_int4_dequant", xs):
            return run.out
    run.cutlass("int4_linear", xs)
    return run.out


def convrot_w4a4_linear(x: torch.Tensor, qweight: torch.Tensor, wscales: torch.Tensor,
                       bias: torch.Tensor | None = None, convrot_groupsize: int = 256,
                       quant_group_size: int = _INT4_GROUP_SIZE, linear_dtype: str = "int4") -> torch.Tensor:
    if linear_dtype not in {"int4", "int8"}:
        raise ValueError(f"ConvRot W4A4 linear_dtype must be 'int4' or 'int8', got {linear_dtype!r}")
    _check_int4_group(quant_group_size)
    k = x.shape[-1]
    if k != qweight.shape[-1] * 2:
        raise ValueError(f"Input K={k} does not match qweight K={qweight.shape[-1] * 2}")
    if k % convrot_groupsize:
        raise ValueError(f"Input K={k} not divisible by convrot_groupsize {convrot_groupsize}")
    flat = _rows(x)
    if linear_dtype == "int4" and (_native_int4(flat) or _turing_int4(flat)):
        q, scales = _rot4(flat, convrot_groupsize, activation=True)
        out = int4_linear(q, qweight, scales, wscales, bias, x.dtype)
    else:
        if _fused8(flat, k, convrot_groupsize):
            q, scales = quantize_int8_rowwise_convrot64(flat, convrot_groupsize)
        elif _basic_convrot8(flat, k, convrot_groupsize):
            q, scales = quantize_int8_rowwise_convrot(flat, convrot_groupsize)
        else:
            q, scales = quantize_int8_rowwise(_rotate(flat, convrot_groupsize, True))
        out = _packed_gemm(q, qweight, scales, wscales, bias, x.dtype, convert_turing=True)
    return out.reshape(*x.shape[:-1], len(qweight))


def int8_linear(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
                bias: torch.Tensor = None, out_dtype: torch.dtype = None, convrot: bool = False,
                convrot_groupsize: int = 256, input_act: str | None = None, input_act_weight: torch.Tensor | None = None,
                input_act_eps: float = 0.0, residual: torch.Tensor | None = None,
                residual_scale: torch.Tensor | None = None) -> torch.Tensor:
    if residual is not None and residual_scale is None:
        raise ValueError("int8_linear: residual requires residual_scale")
    a = _rows(x)
    m, width = a.shape
    n, wk = weight.shape
    k = width // input_act_width(input_act)
    fused_quant = convrot and _fused8(a, k, convrot_groupsize)
    if input_act not in (None, "none") and not fused_quant:
        a = apply_input_act(a, input_act, input_act_weight, input_act_eps)
        input_act = None
    assert k == wk, "Input and weight inner dimensions must match"
    dtype = out_dtype or x.dtype
    weight = weight.contiguous()
    g = convrot_groupsize
    fused_gemv = (m == 1 and fused_quant and _aligned16(weight)
                  and _shared8(m, k) + k < _shared_limit(a.get_device()))
    plain_gemv = m == 1 and not convrot and k % 4 == 0 and (k <= 2560 or (k == 6144 and n <= 128))
    matching = residual is not None and residual.dtype == residual_scale.dtype == dtype
    r = rs = None
    if matching and m == 1 and residual.numel() == residual_scale.numel() == n:
        r = residual.reshape(1, n).contiguous()
        rs = _vector(residual_scale, a.device, dtype)
    if fused_gemv or (plain_gemv and input_act in (None, "none")):
        run = _IntGemm(a, weight, weight_scale, bias, dtype)
        if fused_gemv:
            q = _empty_cuda_tensor(a.device, torch.int8)
            xs = _empty_cuda_tensor(a.device, torch.float32)
        else:
            q, xs = _alloc(a, (1, k), torch.int8), _alloc(a, (1, 1), torch.float32)
        _native("int8_linear_m1", a, q, xs, weight, run.ws, run.bias, run.out, run.code,
                convrot, g, input_act_code(input_act), _act_weight(input_act, input_act_weight, a),
                float(input_act_eps), run.stream, residual=r, residual_scale=rs)
        out, used_residual = run.out, r is not None
    else:
        if fused_quant:
            q, xs = quantize_int8_rowwise_convrot64(a, g, 0, input_act, input_act_weight, input_act_eps)
        elif convrot and _basic_convrot8(a, k, g):
            q, xs = quantize_int8_rowwise_convrot(a, g)
        else:
            q, xs = quantize_int8_rowwise(_rotate(a, g, True) if convrot else a)
        if m == 2 and k % 16 == 0 and not _aligned16(weight):
            weight = weight.clone()
        run = _IntGemm(q, weight, weight_scale, bias, dtype)
        if (m == 1 and k % 4 == 0) or (m == 2 and k % 16 == 0):
            out, used_residual = run.gemv(xs, r, rs), r is not None
        else:
            if matching:
                r = residual.reshape(m, n).contiguous()
                rs = _vector(residual_scale, a.device, dtype)
            out, used_residual = run.int8(xs, r, rs)
    if residual is not None and not used_residual:
        out = apply_residual(out, residual.reshape(out.shape), residual_scale)
    return out.reshape(*x.shape[:-1], n)
