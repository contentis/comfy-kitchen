import sys

import torch

from ...constraints import (
    ExactDims, FunctionConstraints, ParamConstraint, na3d_common_call_rule,
    sol_attn_common_call_rule, with_out_param, with_w4a8_packed_storage,
)
from ...registry import registry
from .adaln import adaln, rms_adaln
from .awq import gemv_awq_w4a16
from .conv3d import fp16_conv3d, fp16_conv3d_out
from .convrot_w4a4 import (
    convrot_w4a4_linear, dequantize_convrot_w4a4_weight, prepare_int4_weight_for_int8_linear,
    quantize_convrot_w4a4_weight,
)
from .group_norm_pad3d import group_norm_silu_pad3d, group_norm_silu_pad3d_out, group_norm_stats3d
from .na import na3d
from .quantization import (
    dequantize_int8_convrot_weight, dequantize_int8_convrot_weight_dtype, dequantize_int8_embedding,
    dequantize_int8_simple, dequantize_int8_simple_dtype, dequantize_mxfp8, dequantize_nvfp4,
    dequantize_per_tensor_fp8, fp16_linear, int8_linear, int8_linear_modulated,
    int8_linear_rms_modulated, quantize_and_rotate_rowwise, quantize_int8_convrot_weight,
    quantize_int8_rowwise, quantize_int8_tensorwise, quantize_mxfp8, quantize_nvfp4,
    quantize_per_tensor_fp8, rotate_int8_convrot_weight, scaled_mm_mxfp8, scaled_mm_nvfp4,
    stochastic_rounding_fp8,
)
from .residual import rms_gated_residual
from .rope import (
    apply_rope, apply_rope_, apply_rope1, apply_rope1_, apply_rope_split_half, apply_rope_split_half_,
    apply_rope_split_half1, apply_rope_split_half1_, rms_rope, rms_rope_, rms_rope1, rms_rope1_,
    rms_rope_split_half, rms_rope_split_half_, rms_rope_split_half1, rms_rope_split_half1_,
)
from .sol_attn import sol_attn
from .svdquant import quantize_svdquant_w4a4, scaled_mm_svdquant_w4a4
from .w4a8_int8 import (
    dequantize_w4a8_int8_weight, quantize_w4a8_int8_weight, w4a8_int8_linear, w4a8_packed_linear,
)
from . import _torch_ops


def _build_constraints() -> dict:
    floating = frozenset((torch.float32, torch.float16, torch.bfloat16))
    devices = frozenset(("cpu", "cuda", "mps", "xpu", "hpu", "meta", "*"))

    def spec(*dtypes, dims=None):
        return ParamConstraint(frozenset(dtypes), shape_rules=() if dims is None else (ExactDims(dims),))

    def call(*rules, **params):
        return FunctionConstraints(params=params, default_devices=devices, call_rules=rules)

    f, f1, f2, f4, f5, f6 = (spec(*floating, dims=d) for d in (None, 1, 2, 4, 5, 6))
    maybe_f = spec(*floating, type(None))
    int_, bool_, str_, float_ = (spec(t) for t in (int, bool, str, float))
    s = spec(torch.float32)
    i8, i8_2 = spec(torch.int8), spec(torch.int8, dims=2)
    u8, u8_2 = spec(torch.uint8), spec(torch.uint8, dims=2)
    e4 = spec(torch.float8_e4m3fn)
    fp8 = spec(torch.float8_e4m3fn, torch.float8_e5m2)
    rel_dtypes = (torch.float8_e4m3fn, torch.float32)
    rotation = dict(group_size=int_, stochastic_rounding=int_)
    weight_i8 = dict(q=i8_2, scale=f, group_size=int_)
    linear = dict(x=f, weight=i8, weight_scale=f, bias=f)
    modulation = dict(out_dtype=f, convrot=bool_, convrot_groupsize=int_)
    w4 = dict(qdata=i8_2, s_rel=spec(*rel_dtypes, dims=2), s_channel=spec(torch.float32, dims=1),
              codebook=spec(torch.float32, dims=1), correction=f2)
    groups = dict(group_size=int_, convrot_groupsize=int_)
    out = {
        "adaln": call(x=f, scale=f, shift=f),
        "rms_adaln": call(x=f, scale=f, shift=f),
        "fp16_conv3d": call(x=f5, weight=f5, bias=maybe_f, residual=maybe_f),
        "group_norm_silu_pad3d": call(x=f5, weight=maybe_f, bias=maybe_f),
        "group_norm_stats3d": call(x=f5),
        "quantize_per_tensor_fp8": call(x=f, scale=s, output_type=fp8),
        "dequantize_per_tensor_fp8": call(x=fp8, scale=f, output_type=f),
        "stochastic_rounding_fp8": call(x=f, rng=u8, output_type=fp8),
        "quantize_nvfp4": call(x=f2, per_tensor_scale=s),
        "dequantize_nvfp4": call(qx=u8_2, per_tensor_scale=s, block_scales=e4, output_type=f),
        "scaled_mm_nvfp4": call(a=u8_2, b=u8_2, tensor_scale_a=s, tensor_scale_b=s,
                               block_scale_a=e4, block_scale_b=e4, out_dtype=f),
        "quantize_svdquant_w4a4": call(x=f2, smooth=f1, lora_down=f2),
        "scaled_mm_svdquant_w4a4": call(act=spec(torch.int8, torch.uint8, dims=2), wgt=i8,
                                      ascales=f2, wscales=f, lora_act_in=f2, lora_up=f),
        "quantize_convrot_w4a4_weight": call(weight=f2, convrot_groupsize=int_, quant_group_size=int_,
                                           stochastic_rounding=int_),
        "dequantize_convrot_w4a4_weight": call(qdata=i8_2, scales=f1, convrot_groupsize=int_,
                                             quant_group_size=int_, output_dtype=f),
        "convrot_w4a4_linear": call(x=f, qweight=i8_2, wscales=f1, bias=f, convrot_groupsize=int_,
                                   quant_group_size=int_, linear_dtype=str_),
        "prepare_int4_weight_for_int8_linear": call(weight=i8_2),
        "quantize_w4a8_int8_weight": call(weight=f2, **groups, symmetric=bool_, scale_dtype=spec(*rel_dtypes),
                                         codebook=bool_),
        "dequantize_w4a8_int8_weight": call(**w4, **groups, output_dtype=f),
        "w4a8_int8_linear": call(x=f, **w4, bias=f, **groups, out_dtype=f),
        "gemv_awq_w4a16": call(x=f, qweight=i8_2, wscales=f2, wzeros=f2),
        "quantize_int8_tensorwise": call(x=f, scale=spec(*floating, float, str), stochastic_rounding=int_),
        "rms_gated_residual": call(activation=f, norm_weight=f, residual=f, gate=f, eps=float_),
        "quantize_int8_rowwise": call(x=f, stochastic_rounding=int_),
        "quantize_and_rotate_rowwise": call(x=f, H=f, **rotation),
        "quantize_int8_convrot_weight": call(weight=f2, **rotation),
        "rotate_int8_convrot_weight": call(weight=f2, group_size=int_),
        "dequantize_int8_convrot_weight": call(**weight_i8),
        "dequantize_int8_convrot_weight_dtype": call(**weight_i8, output_dtype_code=int_),
        "dequantize_int8_embedding": call(q=i8_2, scale=f, indices=spec(torch.int64, torch.int32),
                                        group_size=int_, output_dtype_code=int_),
        "dequantize_int8_simple": call(q=i8, scale=f),
        "dequantize_int8_simple_dtype": call(q=i8, scale=f, output_dtype_code=int_),
        "fp16_linear": call(x=f, weight=f, bias=f, residual=f, residual_scale=f),
        "int8_linear": call(**linear, convrot=bool_, convrot_groupsize=int_),
        "int8_linear_modulated": call(**linear, modulation_scale=f, **modulation),
        "int8_linear_rms_modulated": call(**linear, modulation_scale=f, norm_weight=f, norm_eps=float_, **modulation),
        "na3d": call(na3d_common_call_rule, q=f6, k=f6, v=f6),
        "sol_attn": call(sol_attn_common_call_rule, q=f4, k=f4, v=f4),
    }
    for variant in ("", "_split_half"):
        for name, constraint in (
            ("apply_rope" + variant, call(xq=f, xk=f, freqs_cis=f)),
            ("apply_rope" + variant + "1", call(x=f, freqs_cis=f)),
            ("rms_rope" + variant, call(q=f4, k=f4, freqs_cis=f6, q_scale=f1, k_scale=f1)),
            ("rms_rope" + variant + "1", call(x=f4, freqs_cis=f6, scale=f1)),
        ):
            out[name] = out[name + "_"] = constraint
    if hasattr(torch, "float8_e8m0fnu"):
        mx, e8 = spec(torch.float8_e4m3fn, dims=2), spec(torch.float8_e8m0fnu)
        out.update(quantize_mxfp8=call(x=f2),
                   dequantize_mxfp8=call(qx=mx, block_scales=e8, output_type=f),
                   scaled_mm_mxfp8=call(a=mx, b=mx, block_scale_a=e8, block_scale_b=e8, out_dtype=f))
    for name in ("fp16_conv3d", "group_norm_silu_pad3d"):
        out[name + "_out"] = with_out_param(out[name])
    out["w4a8_packed_linear"] = with_w4a8_packed_storage(out["w4a8_int8_linear"])
    return out


def _register():
    registry.register("eager", sys.modules[__name__], _build_constraints())


__all__ = list(_build_constraints())
for _name in ("quantize_mxfp8", "dequantize_mxfp8", "scaled_mm_mxfp8"):
    if _name not in __all__:
        __all__.append(_name)
_register()
