import torch

from . import backends
from .allocation import set_allocation_context
from .backends import cuda, eager, triton
from .backends.eager.quantization import DTYPE_TO_CODE, mm_int8
from .exceptions import BackendError, BackendNotFoundError, BackendNotImplementedError, NoCapableBackendError
from .float_utils import from_blocked, swap_nibbles, to_blocked
from .registry import registry

try:
    from .backends import ascend
except ImportError as exc:
    if exc.name != "comfy_kitchen.backends.ascend" and not str(exc).startswith("cannot import name 'ascend'"):
        raise

if torch.version.hip:
    from .backends import hip
    _prefer_hip = registry.is_available("hip")
    if _prefer_hip:
        registry.set_priority(["hip", "cuda", "triton", "eager"])
else:
    hip = None
    _prefer_hip = False
    registry.mark_unavailable("hip", "PyTorch ROCm/HIP runtime not available")

_ops = torch.ops.comfy_kitchen


def _dispatch(name, **kwargs):
    return registry.get_implementation(name, kwargs=kwargs)(**kwargs)


def _axis_options(kernel_size, is_causal, dims):
    kernel = [kernel_size] * dims if isinstance(kernel_size, int) else kernel_size
    causal = [bool(is_causal)] * dims if is_causal is None or isinstance(is_causal, bool) else is_causal
    return kernel, causal


def _linear_tiles(m, n, k):
    width, quota = (128, 32) if k > 4096 else (128 if 3072 < n <= 8192 else 256, 96)
    return ((m + 127) // 128) * ((n + width - 1) // width) >= quota


def adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-06) -> torch.Tensor:
    return _ops.adaln(x, scale, shift, eps)


def rms_gated_residual(
    activation: torch.Tensor, norm_weight: torch.Tensor, residual: torch.Tensor, gate: torch.Tensor,
    eps: float = 1e-05,
) -> torch.Tensor:
    return _dispatch("rms_gated_residual", **locals())


def fp16_conv3d(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None, stride: int | tuple[int, int, int] = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    steps = [stride] * 3 if isinstance(stride, int) else list(stride)
    args = (x, weight, bias, residual, steps)
    if out is not None:
        _ops.fp16_conv3d_out(*args, out)
        return out
    return _ops.fp16_conv3d(*args)


def group_norm_silu_pad3d(
    x: torch.Tensor, weight: torch.Tensor | None = None, bias: torch.Tensor | None = None,
    num_groups: int = 32, eps: float = 1e-06, pad: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0),
    silu: bool = True, zero_pad: bool = False, out: torch.Tensor | None = None,
    stats: torch.Tensor | None = None,
) -> torch.Tensor:
    args = (x, weight, bias, num_groups, eps, list(pad), silu, zero_pad)
    if out is not None:
        _ops.group_norm_silu_pad3d_out(*args, out, stats)
        return out
    return _ops.group_norm_silu_pad3d(*args, stats)


def group_norm_stats3d(x: torch.Tensor, num_groups: int = 32, eps: float = 1e-06) -> torch.Tensor:
    return _ops.group_norm_stats3d(x, num_groups, eps)


def rms_adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-06) -> torch.Tensor:
    return _ops.rms_adaln(x, scale, shift, eps)


def na2d(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kernel_size: int | list[int],
    is_causal: bool | list[bool] | None = None, scale: float | None = None,
) -> torch.Tensor:
    kernel, causal = _axis_options(kernel_size, is_causal, 2)
    for label, values in (("kernel_size", kernel), ("is_causal", causal)):
        if len(values) != 2:
            raise ValueError(f"na2d {label} must have 2 elements, got {len(values)}")
    return na3d(q[:, None], k[:, None], v[:, None], [1, *kernel], [False, *causal], scale).squeeze(1)


def na3d(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kernel_size: int | list[int],
    is_causal: bool | list[bool] | None = None, scale: float | None = None,
) -> torch.Tensor:
    kernel, causal = _axis_options(kernel_size, is_causal, 3)
    return _ops.na3d(q, k, v, kernel, causal, scale)


def sol_attn(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tau: float = 1.0, scale: float | None = None,
    sink_blocks: list[int] | None = None, sink_q: list[int] | None = None,
    key_bias: torch.Tensor | None = None, topk_ratio: float = 0.0, tail: bool = True,
    block_len: torch.Tensor | None = None, coarse_gate: torch.Tensor | None = None, token_aug: int = 0,
) -> torch.Tensor:
    return _ops.sol_attn(q, k, v, tau, scale, list(sink_blocks) if sink_blocks is not None else [0, 0],
                         list(sink_q) if sink_q is not None else [0, 0], key_bias, float(topk_ratio),
                         bool(tail), block_len, coarse_gate, int(token_aug))


def sol_attn_is_available(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available() or (device is not None and device.type != "cuda"):
        return False
    backend = "hip" if hip is not None else "cuda"
    rules = registry.get_constraints(backend, "sol_attn")
    if rules is None or not registry.is_available(backend):
        return False
    return hip is not None or (
        cuda._EXT_AVAILABLE and hasattr(cuda._C, "sol_attn")
        and torch.cuda.get_device_capability(device) >= rules.min_compute_capability
    )


def quantize_per_tensor_fp8(
    x: torch.Tensor, scale: torch.Tensor, output_type: torch.dtype = torch.float8_e4m3fn,
) -> torch.Tensor:
    return _ops.quantize_fp8(x, scale, DTYPE_TO_CODE[output_type])


def dequantize_per_tensor_fp8(
    x: torch.Tensor, scale: torch.Tensor, output_type: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return _ops.dequantize_fp8(x, scale, DTYPE_TO_CODE[output_type])


def quantize_nvfp4(
    x: torch.Tensor, per_tensor_scale: torch.Tensor, epsilon: float = 0.0, pad_16x: bool = False,
    hi_first: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _ops.quantize_nvfp4(x, per_tensor_scale, epsilon, pad_16x, hi_first)


def dequantize_nvfp4(
    qx: torch.Tensor, per_tensor_scale: torch.Tensor, block_scales: torch.Tensor,
    output_type: torch.dtype = torch.bfloat16, hi_first: bool = True,
) -> torch.Tensor:
    return _ops.dequantize_nvfp4(qx, per_tensor_scale, block_scales, DTYPE_TO_CODE[output_type], hi_first)


def quantize_mxfp8(x: torch.Tensor, pad_32x: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    return _ops.quantize_mxfp8(x, pad_32x)


def dequantize_mxfp8(
    qx: torch.Tensor, block_scales: torch.Tensor, output_type: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    return _ops.dequantize_mxfp8(qx, block_scales, DTYPE_TO_CODE[output_type])


def quantize_svdquant_w4a4(
    x: torch.Tensor, smooth: torch.Tensor, lora_down: torch.Tensor, pad_size: int = 256,
    act_unsigned: bool = False, lora_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _ops.quantize_svdquant_w4a4(x, smooth, lora_down, pad_size, act_unsigned, lora_x)


def quantize_int8_rowwise(
    x: torch.Tensor, stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _dispatch("quantize_int8_rowwise", **locals())


def quantize_int8_tensorwise(
    x: torch.Tensor, scale: torch.Tensor | float | str | None = None,
    stochastic_rounding: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _dispatch("quantize_int8_tensorwise", **locals())


def dequantize_int8_simple(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return _ops.dequantize_int8_simple(q, scale)


def scaled_mm_nvfp4(
    a: torch.Tensor, b: torch.Tensor, tensor_scale_a: torch.Tensor, tensor_scale_b: torch.Tensor,
    block_scale_a: torch.Tensor, block_scale_b: torch.Tensor, bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None, alpha: torch.Tensor | None = None,
) -> torch.Tensor:
    return _ops.scaled_mm_nvfp4(a, b, tensor_scale_a, tensor_scale_b, block_scale_a, block_scale_b, bias, DTYPE_TO_CODE[torch.bfloat16 if out_dtype is None else out_dtype], alpha)


def scaled_mm_mxfp8(
    a: torch.Tensor, b: torch.Tensor, block_scale_a: torch.Tensor, block_scale_b: torch.Tensor,
    bias: torch.Tensor | None = None, out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return _ops.scaled_mm_mxfp8(a, b, block_scale_a, block_scale_b, bias, DTYPE_TO_CODE[torch.bfloat16 if out_dtype is None else out_dtype])


def scaled_mm_svdquant_w4a4(
    act: torch.Tensor, wgt: torch.Tensor, ascales: torch.Tensor, wscales: torch.Tensor,
    lora_act_in: torch.Tensor, lora_up: torch.Tensor, bias: torch.Tensor | None = None,
    act_unsigned: bool = False,
) -> torch.Tensor:
    return _ops.scaled_mm_svdquant_w4a4(act, wgt, ascales, wscales, lora_act_in, lora_up, bias, act_unsigned)


def gemv_awq_w4a16(
    x: torch.Tensor, qweight: torch.Tensor, wscales: torch.Tensor, wzeros: torch.Tensor,
    bias: torch.Tensor | None = None, group_size: int = 64,
) -> torch.Tensor:
    return _ops.gemv_awq_w4a16(x, qweight, wscales, wzeros, bias, group_size)


def fp16_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None, residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    if _linear_tiles(x.shape[:-1].numel(), weight.size(0), weight.size(1)):
        return _dispatch("fp16_linear", **locals())
    result = torch.nn.functional.linear(x, weight, bias)
    if residual is None:
        return result
    if residual_scale is None:
        raise ValueError("fp16_linear: residual requires residual_scale")
    return residual.to(result.dtype).addcmul(result, residual_scale.to(result.dtype))


def int8_linear(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None, convrot: bool = False, convrot_groupsize: int = 256,
    input_act: str | None = None, input_act_weight: torch.Tensor | None = None,
    input_act_eps: float = 0.0, residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    out_dtype = torch.bfloat16 if out_dtype is None else out_dtype
    return _dispatch("int8_linear", **locals())


def int8_linear_modulated(
    x: torch.Tensor, modulation_scale: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None, out_dtype: torch.dtype | None = None, convrot: bool = False,
    convrot_groupsize: int = 256,
) -> torch.Tensor:
    out_dtype = torch.bfloat16 if out_dtype is None else out_dtype
    return _dispatch("int8_linear_modulated", **locals())


def int8_linear_rms_modulated(
    x: torch.Tensor, norm_weight: torch.Tensor, norm_eps: float, modulation_scale: torch.Tensor,
    weight: torch.Tensor, weight_scale: torch.Tensor, bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None, convrot: bool = False, convrot_groupsize: int = 256,
) -> torch.Tensor:
    out_dtype = torch.bfloat16 if out_dtype is None else out_dtype
    return _dispatch("int8_linear_rms_modulated", **locals())


def apply_rope(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _ops.apply_rope(xq, xk, freqs_cis)


def apply_rope_(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _ops.apply_rope_(xq, xk, freqs_cis)
    return xq, xk


def apply_rope1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _ops.apply_rope1(x, freqs_cis)


def apply_rope1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    _ops.apply_rope1_(x, freqs_cis)
    return x


def apply_rope_split_half(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _ops.apply_rope_split_half(xq, xk, freqs_cis)


def apply_rope_split_half_(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _ops.apply_rope_split_half_(xq, xk, freqs_cis)
    return xq, xk


def apply_rope_split_half1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    return _ops.apply_rope_split_half1(x, freqs_cis)


def apply_rope_split_half1_(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    _ops.apply_rope_split_half1_(x, freqs_cis)
    return x


def rms_rope(
    q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None, epsilon: float = 1e-06,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _ops.rms_rope(q, k, freqs_cis, q_scale, k_scale, epsilon)


def rms_rope_(
    q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None, epsilon: float = 1e-06,
) -> tuple[torch.Tensor, torch.Tensor]:
    _ops.rms_rope_(q, k, freqs_cis, q_scale, k_scale, epsilon)
    return q, k


def rms_rope1(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-06,
) -> torch.Tensor:
    return _ops.rms_rope1(x, freqs_cis, scale, epsilon)


def rms_rope1_(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-06,
) -> torch.Tensor:
    _ops.rms_rope1_(x, freqs_cis, scale, epsilon)
    return x


def rms_rope_split_half(
    q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None, epsilon: float = 1e-06, rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _ops.rms_rope_split_half(q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim)


def rms_rope_split_half_(
    q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor, q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None, epsilon: float = 1e-06, rot_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    _ops.rms_rope_split_half_(q, k, freqs_cis, q_scale, k_scale, epsilon, rot_dim)
    return q, k


def rms_rope_split_half1(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-06,
) -> torch.Tensor:
    return _ops.rms_rope_split_half1(x, freqs_cis, scale, epsilon)


def rms_rope_split_half1_(
    x: torch.Tensor, freqs_cis: torch.Tensor, scale: torch.Tensor, epsilon: float = 1e-06,
) -> torch.Tensor:
    _ops.rms_rope_split_half1_(x, freqs_cis, scale, epsilon)
    return x


def delaunay3d(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _dispatch("delaunay3d", **locals())


def mesh_bvh(triangles: torch.Tensor):
    return _dispatch("mesh_bvh", **locals())


def closest_point_on_mesh(
    bvh, points: torch.Tensor, max_dist: float = float('inf'),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _dispatch("closest_point_on_mesh", **locals())


def closest_hit_on_mesh(
    bvh, origins: torch.Tensor, directions: torch.Tensor, tmin: float = 0.0, tmax: float = float('inf'),
    cull_backface: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _dispatch("closest_hit_on_mesh", **locals())


def connected_components(edges: torch.Tensor, num_nodes: int) -> torch.Tensor:
    return _dispatch("connected_components", **locals())


def edge_collapse_checks(
    vertices: torch.Tensor, faces: torch.Tensor, edges: torch.Tensor, positions: torch.Tensor,
    cos_threshold: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _dispatch("edge_collapse_checks", **locals())


def min_cut(nbr: torch.Tensor, cap: torch.Tensor, s_cap: torch.Tensor, t_cap: torch.Tensor) -> torch.Tensor:
    return _dispatch("min_cut", **locals())


def memmove(dst: torch.Tensor, src: torch.Tensor):
    backend = hip if hip is not None else cuda
    if dst.is_cuda and registry.is_available("hip" if hip is not None else "cuda"):
        return backend.memmove_(dst, src)
    dst.copy_(src.clone())


def list_backends() -> dict:
    return registry.list_backends()


def set_backend_priority(priority: list[str]) -> None:
    return registry.set_priority(priority)


def enable_backend(name: str) -> None:
    return registry.enable(name)


def disable_backend(name: str) -> None:
    return registry.disable(name)


def stochastic_rounding_fp8(
    x: torch.Tensor, rng: torch.Tensor, output_type: torch.dtype = torch.float8_e4m3fn,
) -> torch.Tensor:
    return _dispatch("stochastic_rounding_fp8", **locals())


def use_backend(name: str):
    return registry.use_backend(name)

def sol_attn_chunked(qkv_chunks, t: int, h: int, rope_freqs: torch.Tensor,
                     qk_norm_weights: tuple[torch.Tensor, torch.Tensor], kmean: torch.Tensor | None = None,
                     vscale: torch.Tensor | None = None, tau: float = 1.0, topk_ratio: float = 0.0,
                     scale: float | None = None, sink_blocks: list[int] | None = None,
                     sink_q: list[int] | None = None, rope_eps: float = 1e-6, tail: bool = True,
                     block_len: torch.Tensor | None = None, coarse_gate: torch.Tensor | None = None, token_aug: int = 0):
    backend = hip if hip is not None and _prefer_hip else cuda
    run = backend.sol_attn_chunked
    return run(qkv_chunks, t, h, rope_freqs, qk_norm_weights, kmean, vscale, tau, topk_ratio, scale,
               sink_blocks, sink_q, rope_eps, tail, block_len, coarse_gate, token_aug)


from .flash_attention import (
    flash_attention_decode, flash_attention_decode_gqa, flash_attention_decode_gqa_is_available,
    flash_attention_decode_step_merge, flash_attention_decode_tree_merge,
)
from .flash_attention import is_available as flash_attention_decode_is_available

from . import tensor
from .tensor.convrot_w4a4 import (
    convrot_w4a4_linear, dequantize_convrot_w4a4_weight, quantize_convrot_w4a4_weight,
)
from .tensor.w4a8_int8 import (
    dequantize_w4a8_int8_weight, quantize_w4a8_int8_weight, w4a8_int8_linear,
)

tensor._load_layouts()

from .gated_delta import (
    CTL_INTS as gated_delta_ctl_ints,
    SLOT_MAX as gated_delta_slot_max,
    deferred_buffers as gated_delta_deferred_buffers,
    deferred_is_available as gated_delta_deferred_is_available,
    deltanet_conv_step,
    deltanet_conv_step_deferred,
    gated_delta_decode_deferred,
    gated_delta_decode_fused,
    is_available as gated_delta_decode_is_available,
)

from .sage_attention import (
    PrequantizedInt8Attention, int8_attention, int8_attention_from_prequantized,
    is_available as int8_attention_is_available, prequantize_int8_attention,
)

__all__ = [
    "adaln", "rms_gated_residual", "fp16_conv3d", "group_norm_silu_pad3d", "group_norm_stats3d", "rms_adaln",
    "PrequantizedInt8Attention", "int8_attention", "int8_attention_from_prequantized", "int8_attention_is_available",
    "prequantize_int8_attention", "flash_attention_decode", "flash_attention_decode_gqa",
    "flash_attention_decode_gqa_is_available", "flash_attention_decode_step_merge", "flash_attention_decode_tree_merge",
    "gated_delta_decode_fused", "deltanet_conv_step", "gated_delta_decode_is_available",
    "gated_delta_deferred_is_available", "gated_delta_deferred_buffers", "deltanet_conv_step_deferred",
    "gated_delta_decode_deferred", "gated_delta_ctl_ints", "gated_delta_slot_max", "flash_attention_decode_is_available",
    "na2d", "na3d", "sol_attn", "sol_attn_chunked", "sol_attn_is_available",
    "quantize_per_tensor_fp8", "dequantize_per_tensor_fp8", "quantize_nvfp4", "dequantize_nvfp4",
    "quantize_mxfp8", "dequantize_mxfp8", "quantize_svdquant_w4a4",
    "quantize_convrot_w4a4_weight", "quantize_w4a8_int8_weight", "quantize_int8_rowwise",
    "quantize_int8_tensorwise", "dequantize_int8_simple", "scaled_mm_nvfp4", "scaled_mm_mxfp8",
    "scaled_mm_svdquant_w4a4", "convrot_w4a4_linear", "dequantize_convrot_w4a4_weight",
    "dequantize_w4a8_int8_weight", "gemv_awq_w4a16", "fp16_linear", "int8_linear", "int8_linear_modulated",
    "int8_linear_rms_modulated", "w4a8_int8_linear", "apply_rope", "apply_rope_", "apply_rope1", "apply_rope1_",
    "apply_rope_split_half", "apply_rope_split_half_", "apply_rope_split_half1", "apply_rope_split_half1_",
    "rms_rope", "rms_rope_", "rms_rope1", "rms_rope1_", "rms_rope_split_half", "rms_rope_split_half_",
    "rms_rope_split_half1", "rms_rope_split_half1_", "delaunay3d", "mesh_bvh", "closest_point_on_mesh",
    "closest_hit_on_mesh", "connected_components", "edge_collapse_checks", "min_cut", "swap_nibbles",
    "to_blocked", "from_blocked", "set_allocation_context", "memmove", "list_backends", "set_backend_priority",
    "enable_backend", "disable_backend", "stochastic_rounding_fp8", "use_backend", "BackendError",
    "BackendNotFoundError", "BackendNotImplementedError", "NoCapableBackendError",
]
