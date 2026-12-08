import torch

from ...constraints import (
    DivisibleBy, ExactDims, FunctionConstraints, MinDims, ParamConstraint, ValidationResult,
    na3d_common_call_rule, sol_attn_common_call_rule, with_out_param, with_w4a8_packed_storage,
)
from . import _native_rms_rope_layout


def _na3d_call_rule(kwargs):
    common = na3d_common_call_rule(kwargs)
    q = kwargs.get("q")
    if not common.success or q is None:
        return common
    b, t, h, _, heads, dim = q.shape
    if dim % 16 or dim > 64:
        return ValidationResult.fail("q", "head_dim must be a multiple of 16 and <= 64")
    if t * h > 65535 or b * heads > 65535:
        return ValidationResult.fail("q", "grid dims exceed CUDA limits")
    return common


def _validate_cuda_rms_rope1(kwargs):
    if _native_rms_rope_layout(kwargs["x"], kwargs["freqs_cis"], extension_op="rms_rope1") is None:
        return ValidationResult.fail("x", "CUDA fused RMS-RoPE requires a supported native layout")
    return ValidationResult.ok()


def _validate_cuda_rms_rope(kwargs):
    q, k = kwargs["q"], kwargs["k"]
    qw = kwargs.get("q_scale")
    if qw is None:
        return ValidationResult.fail("q_scale", "is required for fused CUDA RMS-RoPE")
    kw = kwargs.get("k_scale")
    if kw is None:
        kw = qw
    freq = kwargs["freqs_cis"]
    rot = int(kwargs.get("rot_dim") or 0)
    joint = q.shape == k.shape
    op = "rms_rope" if joint else "rms_rope1"
    error = "CUDA fused RMS-RoPE requires a supported native layout"
    if _native_rms_rope_layout(q, freq, extension_op=op, rot_dim=rot) is None:
        return ValidationResult.fail("q", error)
    if k.dtype != q.dtype:
        return ValidationResult.fail("k", "must have the same dtype as q for fused CUDA RMS-RoPE")
    if not joint and _native_rms_rope_layout(k, freq, extension_op=op, rot_dim=rot) is None:
        return ValidationResult.fail("k", error)
    for name, scale, tensor in (("q_scale", qw, q), ("k_scale", kw, k)):
        if scale.shape != (tensor.shape[-1],):
            return ValidationResult.fail(name, f"must be a 1D tensor matching {name[0]} head_dim")
    if joint and kw.dtype != qw.dtype:
        return ValidationResult.fail("k_scale", "must match q_scale dtype for fused CUDA RMS-RoPE")
    return ValidationResult.ok()


def constraints(has_cublas):
    f32, f16, bf16 = torch.float32, torch.float16, torch.bfloat16
    floats, halves = (f32, f16, bf16), (f16, bf16)

    def spec(*dtypes, dims=None, divisible=None, min_dims=None):
        shape = ()
        if dims is not None:
            shape += (ExactDims(dims),)
        if divisible is not None:
            shape += (DivisibleBy(*divisible),)
        if min_dims is not None:
            shape += (MinDims(min_dims),)
        return ParamConstraint(frozenset(dtypes), shape_rules=shape)

    def call(*rules, cc=None, **params):
        return FunctionConstraints(params, frozenset({"cuda"}), cc, rules)

    f, f1, f2, f6 = (spec(*floats, dims=d) for d in (None, 1, 2, 6))
    half, half2, half4, half5 = (spec(*halves, dims=d) for d in (None, 2, 4, 5))
    i8, i8_2, uint8 = spec(torch.int8), spec(torch.int8, dims=2), spec(torch.uint8)
    integer, boolean = spec(int), spec(bool)
    single, single1, single2 = (spec(f32, dims=d) for d in (None, 1, 2))
    index2 = spec(torch.int32, torch.int64, dims=2)
    fp8, e4 = spec(torch.float8_e4m3fn, torch.float8_e5m2), spec(torch.float8_e4m3fn)
    rel_dtypes = torch.float8_e4m3fn, f32
    both_groups = dict(group_size=integer, convrot_groupsize=integer)
    rotation = dict(group_size=integer, stochastic_rounding=integer)
    w4 = dict(qdata=i8_2, s_rel=spec(*rel_dtypes, dims=2), s_channel=single1,
              codebook=single1, correction=f2, **both_groups)
    conv4 = dict(convrot_groupsize=integer, quant_group_size=integer)
    conv4_packed = spec(torch.int8, dims=2, divisible=(1, 32))
    w8 = dict(q=i8_2, scale=f, group_size=integer)
    fp16 = spec(f16)
    sm75, sm80 = (7, 5), (8, 0)
    na = spec(*halves, dims=6)
    mod = call(x=f, scale=f, shift=f)
    out = {
        "sol_attn": call(sol_attn_common_call_rule, cc=sm80, q=half4, k=half4, v=half4),
        "na3d": call(_na3d_call_rule, cc=sm80, q=na, k=na, v=na),
        "delaunay3d": call(cc=sm75, points=spec(f32, torch.float64, dims=2)),
        "mesh_bvh": call(cc=sm75, triangles=spec(f32, dims=3)),
        "closest_point_on_mesh": call(cc=sm75, points=single2),
        "closest_hit_on_mesh": call(cc=sm75, origins=single2, directions=single2),
        "connected_components": call(cc=sm75, edges=index2),
        "edge_collapse_checks": call(cc=sm75, vertices=single2, faces=index2, edges=index2, positions=single2),
        "min_cut": call(cc=sm75, nbr=index2, cap=single2, s_cap=single1, t_cap=single1),
        "adaln": mod,
        "rms_adaln": mod,
        "fp16_conv3d": call(x=spec(f16, dims=5), weight=spec(f16, dims=5),
                          bias=spec(f16, type(None)), residual=spec(f16, type(None))),
        "group_norm_stats3d": call(x=half5),
        "group_norm_silu_pad3d": call(x=half5, weight=spec(*floats, type(None)), bias=spec(*floats, type(None))),
        "quantize_per_tensor_fp8": call(x=f, scale=single, output_type=fp8),
        "dequantize_per_tensor_fp8": call(x=fp8, scale=single, output_type=f),
        "stochastic_rounding_fp8": call(x=f, rng=uint8, output_type=fp8),
        "quantize_nvfp4": call(x=half2, per_tensor_scale=single),
        "quantize_mxfp8": call(x=f2),
        "dequantize_nvfp4": call(qx=spec(torch.uint8, dims=2, divisible=(0, 16)), per_tensor_scale=single,
                                 block_scales=e4, output_type=f),
        "quantize_int8_tensorwise": call(x=f, scale=spec(*floats, float, str), stochastic_rounding=integer),
        "quantize_int8_rowwise": call(x=f, stochastic_rounding=integer),
        "quantize_and_rotate_rowwise": call(x=f, H=f, **rotation),
        "quantize_int8_convrot_weight": call(weight=f2, **rotation),
        "rotate_int8_convrot_weight": call(weight=f2, group_size=integer),
        "quantize_w4a8_int8_weight": call(cc=sm80, weight=f2, **both_groups, symmetric=boolean,
                                         scale_dtype=spec(*rel_dtypes), codebook=boolean),
        "dequantize_w4a8_int8_weight": call(cc=sm80, **w4, output_dtype=f),
        "w4a8_int8_linear": call(cc=sm80, x=f, **w4, bias=f, out_dtype=f),
        "dequantize_int8_convrot_weight": call(**w8),
        "dequantize_int8_convrot_weight_dtype": call(**w8, output_dtype_code=integer),
        "dequantize_int8_simple": call(q=i8, scale=f),
        "dequantize_int8_simple_dtype": call(q=i8, scale=f, output_dtype_code=integer),
        "quantize_svdquant_w4a4": call(cc=sm80, x=spec(*halves, dims=2, divisible=(1, 64)),
                                      smooth=half, lora_down=half2),
        "scaled_mm_svdquant_w4a4": call(cc=sm80, act=i8_2, wgt=i8, ascales=half,
                                        wscales=half, lora_act_in=f, lora_up=half),
        "quantize_convrot_w4a4_weight": call(cc=sm75, weight=spec(*floats, dims=2, divisible=(1, 64)),
                                           **conv4, stochastic_rounding=integer),
        "dequantize_convrot_w4a4_weight": call(cc=sm75, qdata=conv4_packed, scales=f1, **conv4, output_dtype=f),
        "convrot_w4a4_linear": call(cc=sm75, x=spec(*floats, min_dims=2), qweight=conv4_packed,
                                  wscales=f1, bias=f, **conv4, linear_dtype=spec(str)),
        "prepare_int4_weight_for_int8_linear": call(weight=conv4_packed),
        "gemv_awq_w4a16": call(cc=sm80, x=half, qweight=i8_2, wscales=half2, wzeros=half2),
        "fp16_linear": call(cc=sm80, x=spec(f16, min_dims=2), weight=spec(f16, dims=2),
                           bias=fp16, residual=fp16, residual_scale=fp16),
    }
    if has_cublas:
        packed = spec(torch.uint8, dims=2, divisible=(1, 16))
        out["int8_linear"] = call(cc=sm75, x=spec(*floats, min_dims=2), weight=i8_2, weight_scale=single,
                                 bias=f, out_dtype=f, convrot=boolean, convrot_groupsize=integer)
        out["scaled_mm_nvfp4"] = call(cc=(10, 0), a=packed, b=packed, tensor_scale_a=single,
                                     tensor_scale_b=single, block_scale_a=e4, block_scale_b=e4, out_dtype=half)
    for suffix in ("", "_split_half"):
        for stem, one, constraint in (
            ("apply_rope", False, call(xq=half4, xk=half4, freqs_cis=f6)),
            ("apply_rope", True, call(x=half4, freqs_cis=f6)),
            ("rms_rope", False, call(_validate_cuda_rms_rope, q=half4, k=half4, freqs_cis=f6, q_scale=f1, k_scale=f1)),
            ("rms_rope", True, call(_validate_cuda_rms_rope1, x=half4, freqs_cis=f6, scale=f1)),
        ):
            name = stem + suffix + ("1" if one else "")
            out[name] = out[name + "_"] = constraint
    for name in ("fp16_conv3d", "group_norm_silu_pad3d"):
        out[name + "_out"] = with_out_param(out[name])
    out["w4a8_packed_linear"] = with_w4a8_packed_storage(out["w4a8_int8_linear"])
    return out
