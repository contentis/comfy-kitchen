import ctypes
import os
import sys
from contextlib import suppress
from functools import lru_cache
from importlib import util
from pathlib import Path

import torch

from ..._rope_utils import _tensors_overlap, check_rope_inplace, detect_rms_rope_bnhd, trim_rope_freqs
from ...float_utils import roundup
from ...registry import registry
from ...tensor.int8_utils import _rotate_activation
from .._activations import apply_residual
from .._modulation import adaln_prep_modulation
from .. import eager
from ..eager.quantization import DTYPE_CODE_TO_DTYPE, DTYPE_TO_CODE


def _load_extension():
    folder = Path(__file__).parent
    suffix = "pyd" if sys.platform == "win32" else "so"
    path = folder / f"_C.abi3.{suffix}"
    if not path.exists():
        path = next(iter(sorted(folder.glob(f"_C.*.{suffix}"), reverse=True)), path)
    if not path.exists():
        return None, f"Extension file not found: {path}", None

    dll_dir = None
    with suppress(Exception):
        try:
            from nvidia import cu13
            libs = cu13.__path__[0]
        except Exception:
            libs = torch.__path__[0]
        pattern = "cublasLt64" if sys.platform == "win32" else "libcublasLt.so"
        for root, _, files in os.walk(libs):
            if not any(pattern in name for name in files):
                continue
            if sys.platform == "win32":
                dll_dir = os.add_dll_directory(root)
            else:
                for name in files:
                    if "cublasLt" in name and ".so" in name:
                        with suppress(Exception):
                            ctypes.CDLL(os.path.join(root, name), mode=ctypes.RTLD_GLOBAL)
            break
    name = __name__ + "._C"
    try:
        spec = util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            return None, f"Could not create module spec for {path}", dll_dir
        module = util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(name, None)
        reason = str(exc) if isinstance(exc, ImportError) else f"Failed to load extension: {exc}"
        return None, reason, dll_dir
    return module, None, dll_dir


_C, _EXT_ERROR, _dll_handle = _load_extension()
_EXT_AVAILABLE = _C is not None
_CUBLASLT_AVAILABLE = getattr(_C, "HAS_CUBLASLT", False)


def _wrap_for_dlpack(tensor: torch.Tensor):
    # Export on the caller's stream without synchronizing with the default stream.
    return (tensor.detach() if tensor.requires_grad else tensor).__dlpack__(stream=-1)


def _stream(x):
    return torch.cuda.current_stream(x.device).cuda_stream


def _native(op, *args, **kwargs):
    def export(value):
        return _wrap_for_dlpack(value) if isinstance(value, torch.Tensor) else value

    return getattr(_C, op)(*map(export, args), **{key: export(v) for key, v in kwargs.items()})


def _alloc(x, shape, dtype=None):
    return torch.empty(shape, device=x.device, dtype=x.dtype if dtype is None else dtype)


def _rows(x):
    return x.reshape(-1, x.shape[-1]).contiguous()


def _seed(seed):
    return bool(seed and seed > 0), int(seed or 0)


@lru_cache(None)
def _empty_cuda_tensor(device, dtype):
    return torch.empty(0, device=device, dtype=dtype)


@lru_cache(None)
def _cuda_device_capability(device_index):
    return torch.cuda.get_device_capability(device_index)


@lru_cache(None)
def _cuda_device_multiprocessor_count(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@lru_cache(None)
def _cuda_device_l2_bytes(device_index):
    return getattr(torch.cuda.get_device_properties(device_index), "L2_cache_size", 0) or (1 << 30)


def _cuda_device_is_turing(device_index):
    return _cuda_device_capability(device_index) == (7, 5)


@lru_cache(None)
def _cuda_device_is_nvidia_16_series(device_index):
    names = ("1660", "1650", "1630", "T500", "T550", "T600", "MX550", "MX450", "CMP 30HX",
             "T2000", "T1000", "T1200")
    return _cuda_device_is_turing(device_index) and any(
        name in torch.cuda.get_device_name(device_index) for name in names
    )


def _cuda_device_should_use_turing_kernels(device_index):
    return _cuda_device_is_turing(device_index) and not _cuda_device_is_nvidia_16_series(device_index)


def get_cublas_workspace_size_bytes() -> int:
    index = torch.cuda.current_device()
    return (32 if _cuda_device_capability(index)[0] >= 9 else 4) << 20


@lru_cache(None)
def _workspace(device):
    return torch.empty(get_cublas_workspace_size_bytes(), dtype=torch.uint8, device=device)


def get_cublas_workspace() -> torch.Tensor:
    return _workspace(torch.cuda.current_device())


def _aligned16(tensor):
    return tensor.data_ptr() % 16 == 0


def _vector(value, device, dtype):
    if value is None:
        return _empty_cuda_tensor(device, dtype)
    value = value.to(device=device, dtype=dtype).contiguous()
    return value if _aligned16(value) else value.clone()


def quantize_per_tensor_fp8(x: torch.Tensor, scale: torch.Tensor,
                            output_type: torch.dtype = torch.float8_e4m3fn) -> torch.Tensor:
    out = _alloc(x, x.shape, torch.uint8)
    _native("quantize_per_tensor_fp8", x.contiguous(), scale, out, DTYPE_TO_CODE[x.dtype],
            DTYPE_TO_CODE[output_type], x.numel(), _stream(x))
    return out.view(output_type)


def dequantize_per_tensor_fp8(x: torch.Tensor, scale: torch.Tensor,
                              output_type: torch.dtype = torch.bfloat16) -> torch.Tensor:
    assert scale.numel() == 1, "Scale must be a scalar tensor"
    out = _alloc(x, x.shape, output_type)
    _native("dequantize_per_tensor_fp8", x.view(torch.uint8), scale, out, DTYPE_TO_CODE[x.dtype],
            DTYPE_TO_CODE[output_type], x.numel(), _stream(x))
    return out


def stochastic_rounding_fp8(x: torch.Tensor, rng: torch.Tensor,
                            output_type: torch.dtype = torch.float8_e4m3fn) -> torch.Tensor:
    rng = rng.contiguous()
    _native("stochastic_round_fp8", rng, x.contiguous(), DTYPE_TO_CODE[output_type], x.numel(), _stream(x))
    return rng.view(output_type)


def _block_buffers(x, block, pad, packed, dtype):
    assert x.is_contiguous(), "Input tensor must be contiguous"
    rows, cols = x.shape
    if pad:
        rows, cols = roundup(rows, block), roundup(cols, block)
    else:
        assert rows % block == 0, f"num_rows must be divisible by {block}, got {rows}"
        assert cols % block == 0, f"num_cols must be divisible by {block}, got {cols}"
    scales = torch.zeros((roundup(rows, 128), roundup(cols // block, 4)), device=x.device, dtype=torch.uint8)
    return _alloc(x, (rows, cols // packed), dtype), scales


def quantize_nvfp4(x: torch.Tensor, per_tensor_scale: torch.Tensor, epsilon: float = 0.0,
                    pad_16x: bool = False, hi_first: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    q, scales = _block_buffers(x, 16, pad_16x, 2, torch.uint8)
    _native("quantize_nvfp4", x, torch.atleast_1d(per_tensor_scale), q, scales,
            epsilon, pad_16x, hi_first, _stream(x))
    return q, scales.view(torch.float8_e4m3fn)


def quantize_mxfp8(x: torch.Tensor, pad_32x: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    q, scales = _block_buffers(x, 32, pad_32x, 1, torch.float8_e4m3fn)
    _native("quantize_mxfp8", x, q, scales, pad_32x, _stream(x))
    return q, scales.view(torch.float8_e8m0fnu)


def dequantize_nvfp4(qx: torch.Tensor, per_tensor_scale: torch.Tensor, block_scales: torch.Tensor,
                      output_type: torch.dtype = torch.bfloat16, hi_first: bool = True) -> torch.Tensor:
    assert qx.is_contiguous(), "Input tensor must be contiguous"
    rows, packed = qx.shape
    out = _alloc(qx, (rows, 2 * packed), output_type)
    _native("dequantize_nvfp4", qx, torch.atleast_1d(per_tensor_scale), block_scales.view(torch.uint8),
            out, DTYPE_TO_CODE[output_type], hi_first, _stream(qx))
    return out


def scaled_mm_nvfp4(a: torch.Tensor, b: torch.Tensor, tensor_scale_a: torch.Tensor,
                     tensor_scale_b: torch.Tensor, block_scale_a: torch.Tensor, block_scale_b: torch.Tensor,
                     bias: torch.Tensor = None, out_dtype: torch.dtype = None,
                     alpha: torch.Tensor = None) -> torch.Tensor:
    alpha = tensor_scale_a * tensor_scale_b if alpha is None else alpha
    alpha = torch.atleast_1d(alpha.float())
    m, ka = a.shape
    n, kb = b.shape
    assert ka == kb, "Matrix dimensions do not match"
    out = torch.empty((m, n), dtype=out_dtype, device=a.device)
    assert n % 8 == 0, "B tensor must have 8 alignment in N dimension"
    assert block_scale_a.dtype == block_scale_b.dtype, "A and B scale dtype must match"
    if block_scale_a.dtype == getattr(torch, "float8_e8m0fnu", None):
        raise AssertionError("MXFP4 only supports block length 32")
    if block_scale_a.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Unsupported scale dtype: {block_scale_a.dtype}")
    assert alpha.numel() == 1, "alpha must be a scalar"
    groups = roundup(ka // 8, 4)
    assert block_scale_a.shape == (roundup(m, 128), groups), "Invalid A scale shape"
    assert block_scale_b.shape == (roundup(n, 128), groups), "Invalid B scale shape"
    if bias is not None:
        assert bias.dtype in (torch.float16, torch.bfloat16), "Only fp16 and bfloat16 bias are supported."
    if bias is None or not bias.numel():
        bias = _empty_cuda_tensor(a.device, torch.float16)
    _native("cublas_gemm_blockwise_fp4", b, block_scale_b.view(torch.uint8), a,
            block_scale_a.view(torch.uint8), out, DTYPE_TO_CODE[out_dtype], bias,
            get_cublas_workspace(), False, alpha, _stream(a))
    return out


def _row_quant(op, flat, width, params):
    q = _alloc(flat, (flat.shape[0], width), torch.int8)
    scales = _alloc(flat, (flat.shape[0], 1), torch.float32)
    _native(op, flat, q, scales, *params, _stream(flat))
    return q, scales


def _quant_rows(op, x, divisor, params):
    q, scale = _row_quant(op, _rows(x), x.shape[-1] // divisor, params)
    return q.reshape(*x.shape[:-1], q.shape[-1]), scale.reshape(*x.shape[:-1], 1)


def quantize_int8_rowwise(x: torch.Tensor, stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return _quant_rows("quantize_int8_rowwise", x, 1, _seed(stochastic_rounding))


def quantize_int4_rowwise(x: torch.Tensor, stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    k = x.shape[-1]
    if k % 64:
        raise ValueError(f"INT4 rowwise quantization requires K divisible by 64, got {k}")
    return _quant_rows("quantize_int4_rowwise", x, 2, _seed(stochastic_rounding))


def quantize_int4_rowwise_convrot64(x: torch.Tensor, group_size: int,
                                    stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    if group_size not in (16, 64, 256):
        raise ValueError(f"INT4 ConvRot fused quantization requires group_size 16, 64, or 256, got {group_size}")
    if x.shape[-1] % group_size:
        raise ValueError(f"INT4 ConvRot fused quantization requires K divisible by group_size {group_size}, got {x.shape[-1]}")
    return _quant_rows("quantize_int4_rowwise_convrot64", x, 2, (group_size, *_seed(stochastic_rounding)))


def quantize_int4_rowwise_convrot64_to_int8(x: torch.Tensor, group_size: int,
                                            stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    if group_size != 256:
        raise ValueError(f"INT4 fallback INT8 activation quantization requires group_size 256, got {group_size}")
    if x.shape[-1] % group_size:
        raise ValueError(f"INT4 ConvRot fallback quantization requires K divisible by {group_size}, got {x.shape[-1]}")
    return _quant_rows("quantize_int4_rowwise_convrot64_to_int8", x, 1, (group_size, *_seed(stochastic_rounding)))


def quantize_and_rotate_rowwise(x: torch.Tensor, h: torch.Tensor, group_size: int,
                                stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize_int8_rowwise(_rotate_activation(x, h, group_size), stochastic_rounding)


def quantize_int8_tensorwise(x: torch.Tensor, scale: torch.Tensor | float | str | None = None,
                            stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return eager.quantize_int8_tensorwise(x, scale, stochastic_rounding)


def dequantize_int8_simple(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return dequantize_int8_simple_dtype(q, scale, DTYPE_TO_CODE[torch.float32])


def dequantize_int8_simple_dtype(q: torch.Tensor, scale: torch.Tensor, output_dtype_code: int) -> torch.Tensor:
    q = q.contiguous()
    if scale.numel() == 1:
        mode = 0
    elif scale.shape == q.shape:
        mode = 1
    elif q.ndim and scale.shape == (*q.shape[:-1], 1):
        mode = 2
    else:
        return eager.dequantize_int8_simple(q, scale).to(DTYPE_CODE_TO_DTYPE[output_dtype_code])
    out = _alloc(q, q.shape, DTYPE_CODE_TO_DTYPE[output_dtype_code])
    _native("dequantize_int8_simple", q, scale.to(q.device, torch.float32).reshape(-1).contiguous(),
            out, q.shape[-1] if q.ndim else 1, mode, _stream(q))
    return out


def prepare_int4_weight_for_int8_linear(weight: torch.Tensor) -> torch.Tensor:
    if weight.ndim != 2:
        raise ValueError("prepared INT4 fallback weight expects a 2D tensor")
    n, half_k = weight.shape
    out = _alloc(weight, (n, 2 * half_k), torch.int8)
    _native("unpack_int4_to_int8", weight.contiguous(), out, _stream(weight))
    return out


def rotate_int8_convrot_weight(weight: torch.Tensor, group_size: int) -> torch.Tensor:
    out = torch.empty_like(weight)
    _native("rotate_int8_convrot_weight", weight, out, group_size, _stream(weight))
    return out


def _adaln(op, x, scale, shift, eps):
    rows = _rows(x)
    n, d = rows.shape
    scale, sg = adaln_prep_modulation(scale, x, n, d)
    shift, hg = adaln_prep_modulation(shift, x, n, d)
    out = torch.empty_like(rows)
    _native(op, rows, scale, shift, out, n, d, sg, hg, eps, DTYPE_TO_CODE[x.dtype], _stream(x))
    return out.reshape(x.shape)


def adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _adaln("adaln", x, scale, shift, eps)


def rms_adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _adaln("rms_adaln", x, scale, shift, eps)


def na3d(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kernel_size: list[int],
         is_causal: list[bool] | None = None, scale: float | None = None) -> torch.Tensor:
    q = q.contiguous()
    out = torch.empty_like(q)
    causal = (False, False, False) if is_causal is None else is_causal
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    _native("na3d", q, k.contiguous(), v.contiguous(), out, *q.shape,
            *(int(kernel_size[i]) for i in range(3)), *(int(causal[i]) for i in range(3)),
            scale, DTYPE_TO_CODE[q.dtype], _stream(q))
    return out


def pack_w4a8_mma_weight_(dest: torch.Tensor, s_rel: torch.Tensor):
    n, groups = s_rel.shape
    k = groups * 16
    bits = 4 if dest.numel() == n * k * 9 // 16 else 6
    _native("pack_w4a8_mma_inplace", dest, s_rel.view(torch.uint8).clone(),
            _alloc(dest, (2 * k * bits,), torch.uint8), _stream(dest))


def memmove_(dst: torch.Tensor, src: torch.Tensor):
    flags = torch.zeros(dst.nbytes // 65536 + 2, dtype=torch.int32, device=dst.device)
    _native("memmove", dst.view(torch.uint8).view(-1), src.view(torch.uint8).view(-1), flags, _stream(dst))


def _rope_apply(x, freq, other=None, split=False, inplace=False):
    if inplace:
        check_rope_inplace(*(x,) if other is None else (x, other), readonly=(freq,))
    if other is not None and x.shape != other.shape:
        return (_rope_apply(x, freq, split=split, inplace=inplace),
                _rope_apply(other, freq, split=split, inplace=inplace))
    out = x if inplace else torch.empty_like(x)
    partner = other if inplace or other is None else torch.empty_like(other)
    _native("apply_rope", x, freq if split else trim_rope_freqs(x, freq),
            out, other, partner, _stream(x), split)
    return out if other is None else (out, partner)


def _native_rms_rope_layout(x, freqs_cis, *, extension_op, rot_dim=0):
    if (hasattr(_C, extension_op) and x.shape[-1] >= 32 and x.shape[-1] % 32 == 0
            and x.dtype in (torch.float16, torch.bfloat16)):
        return detect_rms_rope_bnhd(x, freqs_cis, rot_dim=rot_dim)
    return None


def _rope_rms(q, freq, qw, eps, k=None, kw=None, split=False, inplace=False, rot_dim=0):
    if kw is None:
        kw = qw
    if inplace:
        check_rope_inplace(*(q,) if k is None else (q, k), readonly=(freq, qw, kw))
    if k is not None and q.shape != k.shape:
        if rot_dim:
            op = eager.rms_rope_split_half_ if inplace else eager.rms_rope_split_half
            return op(q, k, freq, qw, kw, eps, rot_dim=rot_dim)
        return (_rope_rms(q, freq, qw, eps, split=split, inplace=inplace),
                _rope_rms(k, freq, kw, eps, split=split, inplace=inplace))
    op = "rms_rope1" if k is None else "rms_rope"
    assert _native_rms_rope_layout(q, freq, extension_op=op, rot_dim=rot_dim) is not None
    out = q if inplace else torch.empty_like(q)
    if k is None:
        _native(op, q, freq, qw, out, eps, _stream(q), split)
        return out
    kout = k if inplace else torch.empty_like(k)
    _native(op, q, k, freq, qw, kw, out, kout, eps, _stream(q), split, rot_dim)
    return out, kout


def apply_rope(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _rope_apply(xq, freqs_cis, xk, split=False, inplace=False)


def rms_rope(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
             k_scale: torch.Tensor | None = None, epsilon: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    return _rope_rms(q, freqs_cis, q_scale, epsilon, k, k_scale, split=False, inplace=False)


def apply_rope_(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _rope_apply(xq, freqs_cis, xk, split=False, inplace=True)


def rms_rope_(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
             k_scale: torch.Tensor | None = None, epsilon: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    return _rope_rms(q, freqs_cis, q_scale, epsilon, k, k_scale, split=False, inplace=True)


def apply_rope1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _rope_apply(x, freqs_cis, split=False, inplace=False)


def rms_rope1(x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    return _rope_rms(x, freqs_cis, scale, epsilon, split=False, inplace=False)


def apply_rope1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _rope_apply(x, freqs_cis, split=False, inplace=True)


def rms_rope1_(x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    return _rope_rms(x, freqs_cis, scale, epsilon, split=False, inplace=True)


def apply_rope_split_half(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _rope_apply(xq, freqs_cis, xk, split=True, inplace=False)


def rms_rope_split_half(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
             k_scale: torch.Tensor | None = None, epsilon: float = 1e-6, rot_dim: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return _rope_rms(q, freqs_cis, q_scale, epsilon, k, k_scale, split=True, inplace=False, rot_dim=rot_dim)


def apply_rope_split_half_(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _rope_apply(xq, freqs_cis, xk, split=True, inplace=True)


def rms_rope_split_half_(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
             k_scale: torch.Tensor | None = None, epsilon: float = 1e-6, rot_dim: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return _rope_rms(q, freqs_cis, q_scale, epsilon, k, k_scale, split=True, inplace=True, rot_dim=rot_dim)


def apply_rope_split_half1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _rope_apply(x, freqs_cis, split=True, inplace=False)


def rms_rope_split_half1(x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    return _rope_rms(x, freqs_cis, scale, epsilon, split=True, inplace=False)


def apply_rope_split_half1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _rope_apply(x, freqs_cis, split=True, inplace=True)


def rms_rope_split_half1_(x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    return _rope_rms(x, freqs_cis, scale, epsilon, split=True, inplace=True)


@lru_cache(None)
def _zero_vector(n, device, dtype=torch.float16):
    return torch.zeros(n, device=device, dtype=dtype)


def _ndhwc_strides(tensor):
    n, c, *_ = tensor.shape
    sn, sc, sd, sh, sw = tensor.stride()
    layout = sw, sh, sd, sn if n > 1 else 0
    if sc == 1 and sw == c and all(s % 8 == 0 and s <= 2**31 - 1 for s in layout):
        return layout
    return None


def _cutlass_fp16_conv3d(x, weight, bias, residual, stride, config=-1, out=None):
    n, c, d, h, w = x.shape
    k, wc, t, r, s = weight.shape
    if min(stride) < 1:
        return None
    sd, sh, sw = stride
    z, p, q = (d - t) // sd + 1, (h - r) // sh + 1, (w - s) // sw + 1
    shape = n, k, z, p, q
    half = torch.float16
    if (not x.is_cuda or weight.device != x.device or x.dtype != half or weight.dtype != half
            or c != wc or (c >= 8 and c % 8) or k % 8 or min(z, p, q) <= 0
            or (bias is not None and (bias.dtype != half or bias.shape != (k,)))
            or (residual is not None and (residual.dtype != half or residual.shape != shape))):
        return None
    if c < 8:
        pad = (0, 0, 0, 0, 0, 0, 0, 8 - c)
        x, weight = (torch.nn.functional.pad(v, pad) for v in (x, weight))
        c = 8
    fmt = torch.channels_last_3d
    xs = _ndhwc_strides(x)
    if xs is None or x.is_contiguous(memory_format=fmt):
        x, xs = x.contiguous(memory_format=fmt), (0,) * 4
    weight = weight.contiguous(memory_format=fmt)
    bias = _zero_vector(k, x.device) if bias is None else bias.contiguous()
    residual = _zero_vector(k, x.device) if residual is None else residual.contiguous(memory_format=fmt)
    ys = (0,) * 4
    if out is None:
        out = torch.empty(shape, dtype=half, device=x.device, memory_format=fmt)
    elif (out.shape, out.dtype, out.device) != (shape, half, x.device):
        raise ValueError("fp16_conv3d: out must be an fp16 [N, K, Z, P, Q] tensor on x's device")
    elif not out.is_contiguous(memory_format=fmt):
        ys = _ndhwc_strides(out)
        if ys != (k, q * k, p * q * k, z * p * q * k if n > 1 else 0):
            return None
    if all(map(_aligned16, (x, weight, bias, residual, out))) and _native(
        "cutlass_fp16_conv3d", x, weight, bias, residual, out,
        n, d, h, w, c, k, t, r, s, sd, sh, sw, _stream(x), config, *xs, *ys,
    ):
        return out
    return None


def fp16_conv3d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
                residual: torch.Tensor | None, stride: list[int]) -> torch.Tensor:
    result = _cutlass_fp16_conv3d(x, weight, bias, residual, stride)
    if result is None:
        result = torch.nn.functional.conv3d(x, weight, bias, stride=stride).contiguous(
            memory_format=torch.channels_last_3d)
        if residual is not None:
            result = result + residual
    return result


def fp16_conv3d_out(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None,
                    residual: torch.Tensor | None, stride: list[int], out: torch.Tensor) -> None:
    if _cutlass_fp16_conv3d(x, weight, bias, residual, stride, out=out) is None:
        result = torch.nn.functional.conv3d(x, weight, bias, stride=stride)
        out.copy_(result if residual is None else result + residual)


def _ndhwc_rows(x):
    b, c, t, h, w = x.shape
    sb, sc, _, sh, sw = x.stride()
    if t == 1 and sc == 1 and sw == c and sh > w * c and sh % 8 == 0 and (b == 1 or sb == h * sh):
        return x, sh
    return x.contiguous(memory_format=torch.channels_last_3d), w * c


def _writes_packed_ndhwc(out):
    if out.is_contiguous(memory_format=torch.channels_last_3d):
        return True
    b, c, _, h, w = out.shape
    return b == 1 and out.stride()[1:] == (1, h * w * c, w * c, c)


def group_norm_silu_pad3d(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None,
                          num_groups: int, eps: float, pad: list[int], silu: bool,
                          zero_pad: bool = False, out: torch.Tensor | None = None,
                          stats: torch.Tensor | None = None) -> torch.Tensor:
    b, c, t, h, w = x.shape
    left, right, top, bottom, front = pad
    if min(pad) < 0:
        raise ValueError("group_norm_silu_pad3d: padding must be non-negative")
    if weight is not None:
        weight = weight.to(x.dtype).contiguous()
        bias = _zero_vector(c, x.device, x.dtype) if bias is None else bias.to(x.dtype).contiguous()
    if stats is not None and (stats.shape, stats.dtype, stats.device) != ((b * t, num_groups, 2), torch.float32, x.device):
        raise ValueError(f"group_norm_silu_pad3d: stats must be float32 [{b * t}, {num_groups}, 2] on {x.device}")
    supported = not (c % 8 or c > 2048 or (weight is not None and (c % num_groups or num_groups > 1024))
                     or (not zero_pad and (max(left, right) >= w or max(top, bottom) >= h))
                     or b * (t + front) > 65535)
    if supported:
        x, row_stride = _ndhwc_rows(x)
    if not supported or not _aligned16(x):
        result = eager.group_norm_silu_pad3d(x, weight, bias, num_groups, eps, pad, silu, zero_pad, stats=stats)
    else:
        if out is not None and _writes_packed_ndhwc(out) and _aligned16(out) and not _tensors_overlap(out, x):
            result = out
        else:
            result = torch.empty((b, c, t + front, h + top + bottom, w + left + right),
                                 dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
        empty = _empty_cuda_tensor(x.device, torch.float32)
        scratch = empty
        if weight is None:
            weight = bias = empty
        elif stats is None:
            n = 2 * b * t * (((h * w + 1023) // 1024) * c + num_groups)
            scratch = _alloc(x, (n,), torch.float32)
        _native("group_norm_silu_pad3d", x, weight, bias, result, scratch,
                empty if stats is None else stats.contiguous(), b, c, t, h, w, num_groups, eps,
                left, right, top, bottom, front, silu, zero_pad, row_stride, DTYPE_TO_CODE[x.dtype], _stream(x))
    return out.copy_(result) if out is not None and out is not result else result


def group_norm_silu_pad3d_out(x, weight, bias, num_groups, eps, pad, silu, zero_pad, out, stats=None) -> None:
    group_norm_silu_pad3d(x, weight, bias, num_groups, eps, pad, silu, zero_pad, out, stats)


def group_norm_stats3d(x: torch.Tensor, num_groups: int, eps: float) -> torch.Tensor:
    b, c, t, h, w = x.shape
    if c % 8 or c > 2048 or c % num_groups or num_groups > 1024 or b * t > 65535:
        return eager.group_norm_stats3d(x, num_groups, eps)
    x, row_stride = _ndhwc_rows(x)
    if not _aligned16(x):
        return eager.group_norm_stats3d(x, num_groups, eps)
    stats = _alloc(x, (b * t, num_groups, 2), torch.float32)
    scratch = _alloc(x, (2 * b * t * ((h * w + 1023) // 1024) * c,), torch.float32)
    _native("group_norm_stats3d", x, scratch, stats, b, c, t, h, w, num_groups, eps,
            row_stride, DTYPE_TO_CODE[x.dtype], _stream(x))
    return stats


def fp16_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None,
                residual: torch.Tensor | None = None, residual_scale: torch.Tensor | None = None) -> torch.Tensor:
    if residual is not None and residual_scale is None:
        raise ValueError("fp16_linear: residual requires residual_scale")
    a = _rows(x)
    half = torch.float16
    if (x.dtype != half or weight.dtype != half or not weight.is_cuda or weight.device != x.device
            or not _aligned16(a) or not _aligned16(weight) or (bias is not None and bias.dtype != half)
            or (residual is not None and (residual.dtype != half or residual_scale.dtype != half
                                         or not _aligned16(residual)))):
        return apply_residual(torch.nn.functional.linear(x, weight, bias), residual, residual_scale)
    weight = weight.contiguous()
    out = _alloc(a, (len(a), len(weight)))
    b = _vector(bias, a.device, half)
    stream = _stream(x)
    r = None if residual is None else residual.reshape(out.shape).contiguous()
    if r is None or not _native("cutlass_fp16_linear_residual", a, weight, b,
                                _vector(residual_scale, a.device, half), r, out, stream):
        if not _native("cutlass_fp16_linear", a, weight, b, out, stream):
            out = torch.nn.functional.linear(a, weight, bias)
        out = apply_residual(out, r, residual_scale)
    return out.reshape(*x.shape[:-1], len(weight))


def _env_enabled(name, default=""):
    return os.getenv("COMFY_KITCHEN_SVDQUANT_" + name, default).lower() in {"1", "true", "yes", "on"}


_svd_buffers = {}


def quantize_svdquant_w4a4(x: torch.Tensor, smooth: torch.Tensor, lora_down: torch.Tensor, pad_size: int = 256,
                          act_unsigned: bool = False, lora_x: torch.Tensor | None = None
                          ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert x.ndim == 2 and x.is_contiguous(), "x must be 2D contiguous"
    m, k = x.shape
    assert k % 64 == 0, f"K={k} must be divisible by group_size=64"
    rows, rank = roundup(m, pad_size), lora_down.shape[1]
    dtype = torch.float32 if _env_enabled("LORA_ACT_FP32") else x.dtype
    stream = _stream(x)
    reuse = os.getenv("COMFY_KITCHEN_SVDQUANT_REUSE_WORKSPACE", "1").lower() not in {"0", "false", "no", "off"}
    key = x.device, stream, x.dtype, dtype, rows, k, rank
    buffers = _svd_buffers.get(key) if reuse else None
    if buffers is None:
        buffers = (_alloc(x, (rows, k // 2), torch.uint8), _alloc(x, (k // 64, rows)), _alloc(x, (rows, rank), dtype))
        if reuse:
            _svd_buffers[key] = buffers
    q, scales, lora = buffers
    _native("svdquant_quantize_w4a4", x, smooth, lora_down, q, scales, lora, bool(act_unsigned), stream)
    if m:
        source = x if lora_x is None else lora_x
        active = lora[:m]
        if active.dtype == source.dtype and active.is_contiguous():
            torch.mm(source, lora_down, out=active)
        else:
            active.copy_(source @ lora_down, non_blocking=True)
    if m < rows:
        lora[m:].zero_()
    return q.view(torch.int8), scales, lora


def _lora_rows(lora):
    if lora.ndim != 3:
        return lora
    tiles, rank, _ = lora.shape
    size = tiles * 128, rank
    cached = getattr(lora, "_ck_natural_lora_up", None)
    if cached is None or (cached.device, cached.dtype, cached.shape) != (lora.device, lora.dtype, size):
        cached = lora.transpose(1, 2).reshape(size).contiguous()
        lora._ck_natural_lora_up = cached
    return cached


def scaled_mm_svdquant_w4a4(act: torch.Tensor, wgt: torch.Tensor, ascales: torch.Tensor, wscales: torch.Tensor,
                            lora_act_in: torch.Tensor, lora_up: torch.Tensor, bias: torch.Tensor | None = None,
                            act_unsigned: bool = False) -> torch.Tensor:
    tiled = wgt.ndim == 4
    n = wgt.shape[0] * (128 if tiled else 1)
    out = _alloc(act, (len(act), n), lora_up.dtype)
    if bias is None:
        bias = _empty_cuda_tensor(act.device, out.dtype)
    fuse = (tiled == (lora_up.ndim == 3)) and lora_act_in.dtype == out.dtype and _env_enabled("FUSE_LORA_UP", "1")
    _native("svdquant_scaled_mm_w4a4", act.view(torch.uint8), wgt.view(torch.uint8), ascales, wscales,
            lora_act_in, lora_up, bias, out, act_unsigned, _env_enabled("FAST_ACCUM"),
            _env_enabled("SHARED_SCALE", "1" if tiled else "0"), fuse, _stream(act))
    if not fuse:
        out.addmm_(lora_act_in.to(out.dtype), _lora_rows(lora_up).t())
    return out


def gemv_awq_w4a16(x: torch.Tensor, qweight: torch.Tensor, wscales: torch.Tensor, wzeros: torch.Tensor,
                   bias: torch.Tensor | None = None, group_size: int = 64) -> torch.Tensor:
    flat = _rows(x)
    m, k = flat.shape
    n, packed = qweight.shape
    if k % group_size:
        raise ValueError(f"K={k} not divisible by group_size={group_size}")
    if packed * 2 != k:
        raise ValueError(f"qweight K//2={packed} inconsistent with x K={k}")
    flat = flat.to(wscales.dtype)
    if m > 256:
        out = eager.gemv_awq_w4a16(flat, qweight, wscales, wzeros, group_size=group_size)
    else:
        out = _alloc(flat, (m, n))
        _native("awq_w4a16", flat, qweight.view(torch.uint8), wscales, wzeros, out, group_size, _stream(x))
    if bias is not None:
        out.add_(bias)
    return out.reshape(*x.shape[:-1], n)


from ._geometry import (
    MeshBVH, closest_hit_on_mesh, closest_point_on_mesh, connected_components, delaunay3d,
    edge_collapse_checks, mesh_bvh, min_cut,
)
from ._integer import (
    convrot_w4a4_linear, dequantize_convrot_w4a4_weight, dequantize_int8_convrot_weight,
    dequantize_int8_convrot_weight_dtype, int4_linear, int8_gemv_dequant, int8_linear,
    quantize_convrot_w4a4_weight, quantize_int8_convrot_staged, quantize_int8_convrot_weight,
    quantize_int8_rowwise_convrot, quantize_int8_rowwise_convrot64,
)
from ._sparse import sol_attn, sol_attn_chunked
from ._wxa import dequantize_w4a8_int8_weight, quantize_w4a8_int8_weight, w4a8_int8_linear, w4a8_packed_linear
from ._capabilities import constraints as _constraints


__all__ = [
    "na3d", "delaunay3d", "mesh_bvh", "closest_point_on_mesh", "closest_hit_on_mesh",
    "connected_components", "edge_collapse_checks", "min_cut", "sol_attn", "sol_attn_chunked",
    "adaln", "fp16_conv3d", "fp16_conv3d_out", "group_norm_silu_pad3d", "group_norm_silu_pad3d_out",
    "group_norm_stats3d", "rms_adaln", "apply_rope", "apply_rope_", "apply_rope1", "apply_rope1_",
    "apply_rope_split_half", "apply_rope_split_half_", "apply_rope_split_half1", "apply_rope_split_half1_",
    "rms_rope", "rms_rope_", "rms_rope1", "rms_rope1_", "rms_rope_split_half", "rms_rope_split_half_",
    "rms_rope_split_half1", "rms_rope_split_half1_", "dequantize_nvfp4", "dequantize_per_tensor_fp8",
    "dequantize_int8_simple", "dequantize_int8_simple_dtype", "dequantize_int8_convrot_weight",
    "dequantize_int8_convrot_weight_dtype", "dequantize_convrot_w4a4_weight", "dequantize_w4a8_int8_weight",
    "fp16_linear", "int8_linear", "w4a8_int8_linear", "w4a8_packed_linear", "int4_linear",
    "convrot_w4a4_linear", "prepare_int4_weight_for_int8_linear", "quantize_int8_tensorwise",
    "quantize_int8_rowwise", "quantize_int4_rowwise", "quantize_int4_rowwise_convrot64",
    "quantize_int4_rowwise_convrot64_to_int8", "quantize_convrot_w4a4_weight", "quantize_w4a8_int8_weight",
    "quantize_int8_convrot_weight", "rotate_int8_convrot_weight", "quantize_int8_rowwise_convrot64",
    "quantize_and_rotate_rowwise", "gemv_awq_w4a16", "quantize_mxfp8", "quantize_nvfp4",
    "quantize_per_tensor_fp8", "quantize_svdquant_w4a4", "scaled_mm_nvfp4",
    "scaled_mm_svdquant_w4a4", "stochastic_rounding_fp8",
]


def _build_constraints() -> dict:
    return _constraints(_CUBLASLT_AVAILABLE)


def _register():
    if not _EXT_AVAILABLE:
        registry.mark_unavailable("cuda", _EXT_ERROR)
    elif not torch.cuda.is_available():
        registry.mark_unavailable("cuda", "CUDA not available on this system")
    else:
        registry.register("cuda", sys.modules[__name__], _build_constraints())


_register()
