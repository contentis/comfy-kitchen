import math
from dataclasses import dataclass

import torch
from torch.nn.functional import pad

from .backends.eager.quantization import DTYPE_TO_CODE
from .flash_attention import _cuda_backend, _hip_backend

CTA_K = 64
LARGE_CTA_K = 128
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_DEVICE_ERROR = ("INT8 attention requires the comfy-kitchen CUDA extension on SM75 or newer, "
                 "or the HIP extension on an AMD device with matrix cores (RDNA3 or newer)")


@dataclass(frozen=True, slots=True)
class PrequantizedInt8Attention:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    q_scale: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    original_head_dim: int
    input_dtype: torch.dtype
    attention_scale: float
    cta_k: int
    attn_mask: torch.Tensor | None


def is_available(device: torch.device | None = None) -> bool:
    if (device is not None and device.type != "cuda") or not torch.cuda.is_available():
        return False
    if _hip_backend is not None:
        return _hip_backend.int8_attention_is_available()
    return _cuda_backend._EXT_AVAILABLE and torch.cuda.get_device_capability(device) >= (7, 5)


def _stream(tensor):
    return torch.cuda.current_stream(tensor.device).cuda_stream


def _dl(tensor):
    return None if tensor is None else _cuda_backend._wrap_for_dlpack(tensor)


def _validate(q, k, v, mask):
    if any(t.ndim != 4 for t in (q, k, v)):
        raise ValueError("q, k, and v must have shape [batch, heads, sequence, head_dim]")
    if q.dtype not in _DTYPES:
        raise TypeError(f"q, k, and v must be float32, float16, or bfloat16, got {q.dtype}")
    if not q.dtype == k.dtype == v.dtype:
        raise TypeError(f"q, k, and v must have the same dtype, got {q.dtype}, {k.dtype}, and {v.dtype}")
    if not q.is_cuda or not q.device == k.device == v.device:
        raise ValueError("q, k, and v must be on the same CUDA device")
    if not is_available(q.device):
        raise RuntimeError(_DEVICE_ERROR)
    batch, heads, rows, dim = q.shape
    kb, kh, capacity, kd = k.shape
    if v.shape != (batch, kh, capacity, dim):
        raise ValueError(f"v must have shape [q.batch, k.heads, k.sequence, q.head_dim], got {tuple(v.shape)}")
    if (kb, kd) != (batch, dim):
        raise ValueError(f"q and k batch/head dimensions must match, got {tuple(q.shape)} and {tuple(k.shape)}")
    if min(batch, heads, kh, rows, capacity) == 0:
        raise ValueError("batch, head counts, and sequence lengths must be positive")
    if heads % kh:
        raise ValueError(f"q head count ({heads}) must be divisible by k/v head count ({kh})")
    if not 1 <= dim <= 256:
        raise ValueError(f"head_dim must be in [1, 256], got {dim}")
    if any(t.stride(-1) != 1 for t in (q, k, v)):
        raise ValueError("the last dimension of q, k, and v must be contiguous")
    if mask is None:
        return None
    if mask.device != q.device:
        raise ValueError("attn_mask must be on the same CUDA device as q, k, and v")
    if mask.dtype not in (torch.bool, *_DTYPES):
        raise TypeError("attn_mask must be bool, float16, bfloat16, or float32")
    try:
        return mask.expand(batch, heads, rows, capacity)
    except RuntimeError as err:
        raise ValueError(f"attn_mask must be broadcastable to [{batch}, {heads}, {rows}, {capacity}], "
                         f"got {tuple(mask.shape)}") from err


def _prepare_mask(mask, scale, fuse_short):
    hip = _hip_backend
    if hip is not None and fuse_short:
        if hip._sage_can_fuse_dense_mask(mask):
            return mask
        if mask is not None:
            rows, capacity = mask.shape[-2:]
            if rows <= 256 and 64 < capacity <= 2048 and (mask.stride(2) == 0 or rows == 1):
                return mask
    if mask is None:
        return None
    if hip is None:
        if mask.size(-1) <= 1024 or mask.stride(2) != 0 or scale <= 0:
            return mask
    elif mask.size(-1) <= 64:
        return mask
    b, h = (mask.size(i) if mask.stride(i) else 1 for i in (0, 1))
    compact = mask[:b, :h]
    stream = _stream(mask)
    if hip is not None and mask.stride(2) and mask.size(2) > 1:
        packed = hip._sage_dense_mask_buffer(mask)
        hip._C.sage_prepare_dense_mask(hip._dl(compact), hip._dl(packed), stream)
        return packed
    tile = LARGE_CTA_K if hip is None else hip._SAGE_CTA_K
    width = ((math.ceil(mask.size(-1) / tile) * (tile + 1) + 3) // 4) * 4
    packed = mask.new_empty((b, h, width), dtype=torch.float32)
    backend, wrap = (_cuda_backend, _dl) if hip is None else (hip, hip._dl)
    backend._C.sage_prepare_key_mask(wrap(compact[:, :, :1]), wrap(packed), stream)
    return packed


def _prepare(q, k, v, scale, mask, *, fused=False):
    mask = _validate(q, k, v, mask)
    original = q.size(-1)
    width = next(d for d in (64, 128, 256) if d >= original)
    effective = original ** -0.5 if scale is None else float(scale)
    if not math.isfinite(effective):
        raise ValueError(f"scale must be finite, got {effective}")
    if original != width:
        q, k, v = (pad(t, (0, width - original)) for t in (q, k, v))
    return q, k, v, original, effective, _prepare_mask(mask, effective, fused and width <= 128)


def _cuda_buffers(q, k, mask):
    b, qh, rows, dim = q.shape
    _, kh, capacity, _ = k.shape
    dense = mask is not None and mask.ndim == 4
    tile = LARGE_CTA_K if not dense and dim >= 128 and capacity > 1024 else CTA_K
    key_blocks = (capacity + tile - 1) // tile
    anchors = q.new_empty((b, kh), dtype=torch.int32)
    q8 = torch.empty_like(q, dtype=torch.int8, memory_format=torch.contiguous_format)
    k8 = torch.empty_like(k, dtype=torch.int8, memory_format=torch.contiguous_format)
    qs = q.new_empty((b, qh, ((rows + 127) // 128) * (64 if dim == 256 else 32)), dtype=torch.float32)
    ks = q.new_empty((b, kh, key_blocks * 4), dtype=torch.float32)
    vs = q.new_empty((b * kh * dim,), dtype=torch.float32)
    v8 = q.new_empty((vs.numel(), key_blocks * tile), dtype=torch.int8)
    return tile, anchors, (q8, qs, k8, ks, v8, vs)


def _result_dtype(dtype):
    return torch.bfloat16 if dtype == torch.float32 else dtype


def _int8_attention(q, k, v, scale, attn_mask):
    q, k, v, dim, scale, mask = _prepare(q, k, v, scale, attn_mask, fused=True)
    dtype = _result_dtype(q.dtype)
    if _hip_backend is not None:
        result = _hip_backend.sage_int8_sdpa(q, k, v, attention_scale=scale, attn_mask=mask)
    else:
        tile, anchors, packed = _cuda_buffers(q, k, mask)
        result = q.new_empty(q.shape, dtype=dtype)
        args = map(_dl, (q, k, v, result, *packed))
        _cuda_backend._C.sage_sdpa(*args, scale, DTYPE_TO_CODE[q.dtype], DTYPE_TO_CODE[dtype],
                                  _stream(q), anchors.data_ptr(), _dl(mask), tile)
    return result[..., :dim].to(q.dtype)


def prequantize_int8_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
                               scale: float | None = None,
                               attn_mask: torch.Tensor | None = None) -> PrequantizedInt8Attention:
    q, k, v, dim, factor, mask = _prepare(q, k, v, scale, attn_mask)
    if _hip_backend is not None:
        tile = _hip_backend._sage_cta_k(q.size(-1), k.size(2), mask is not None)
        packed = _hip_backend.sage_int8_quantize(q, k, v, cta_k=tile)
        tensors = tuple(packed[key] for key in ("q_int8", "k_int8", "v_int8", "q_scale", "k_scale", "v_scale"))
    else:
        tile, anchors, packed = _cuda_buffers(q, k, mask)
        _cuda_backend._C.sage_sdpa_quantize(*map(_dl, (q, k, v, *packed)), tile, DTYPE_TO_CODE[q.dtype],
                                           _stream(q), anchors.data_ptr())
        tensors = packed[::2] + packed[1::2]
    return PrequantizedInt8Attention(*tensors, dim, q.dtype, factor, tile, mask)


def int8_attention_from_prequantized(quantized: PrequantizedInt8Attention) -> torch.Tensor:
    p = quantized
    if not isinstance(p, PrequantizedInt8Attention):
        raise TypeError(f"quantized must be returned by prequantize_int8_attention, got {type(p).__name__}")
    q, k, v, mask = p.q, p.k, p.v, p.attn_mask
    scales = (p.q_scale, p.k_scale, p.v_scale)
    if not q.is_cuda:
        raise ValueError("prequantized INT8 attention tensors must be on a CUDA device")
    if any(t.device != q.device for t in (k, v, *scales)):
        raise ValueError("prequantized INT8 attention tensors must be on the same CUDA device")
    if mask is not None and mask.device != q.device:
        raise ValueError("attn_mask must be on the same CUDA device as the packed tensors")
    if not is_available(q.device):
        raise RuntimeError(_DEVICE_ERROR)
    dtype = _result_dtype(p.input_dtype)
    if _hip_backend is not None:
        result = _hip_backend.sage_int8_attend(q, k, v, *scales, attention_scale=p.attention_scale,
                                               attn_mask=mask, output_dtype=dtype, cta_k=p.cta_k)
    else:
        result = q.new_empty(q.shape, dtype=dtype)
        _cuda_backend._C.sage_sdpa_prequantized(*map(_dl, (q, k, v, result, *scales)), p.cta_k,
                                               p.attention_scale, DTYPE_TO_CODE[dtype], _stream(q), _dl(mask))
    return result[..., :p.original_head_dim].to(p.input_dtype)


@torch.library.custom_op("comfy_kitchen::int8_attention", mutates_args=())
def _unmasked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None) -> torch.Tensor:
    return _int8_attention(q, k, v, scale, None)


@torch.library.custom_op("comfy_kitchen::int8_attention_masked", mutates_args=())
def _masked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_mask: torch.Tensor,
            scale: float | None) -> torch.Tensor:
    return _int8_attention(q, k, v, scale, attn_mask)


def _fake(q, *args, **kwargs):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


_unmasked.register_fake(_fake)
_masked.register_fake(_fake)


def int8_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, scale: float | None = None,
                   attn_mask: torch.Tensor | None = None) -> torch.Tensor:
    if attn_mask is not None:
        return _masked(q, k, v, attn_mask, scale)
    return _unmasked(q, k, v, scale)
