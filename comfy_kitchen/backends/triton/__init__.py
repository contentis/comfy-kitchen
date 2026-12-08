import sys

import torch

from comfy_kitchen.constraints import (
    ExactDims, FunctionConstraints, ParamConstraint, ValidationResult, na3d_common_call_rule,
)
from comfy_kitchen.registry import registry

__all__ = [
    "adaln", "na3d", "rms_adaln",
    "apply_rope", "apply_rope_", "apply_rope1", "apply_rope1_",
    "apply_rope_split_half", "apply_rope_split_half_",
    "apply_rope_split_half1", "apply_rope_split_half1_",
    "rms_rope", "rms_rope_", "rms_rope1", "rms_rope1_",
    "rms_rope_split_half", "rms_rope_split_half_",
    "rms_rope_split_half1", "rms_rope_split_half1_",
    "dequantize_nvfp4", "dequantize_per_tensor_fp8", "quantize_mxfp8",
    "quantize_nvfp4", "quantize_per_tensor_fp8", "int8_linear",
    "quantize_int8_rowwise", "quantize_and_rotate_rowwise", "w4a8_int8_linear",
]

try:
    from ._attention import adaln, na3d, rms_adaln
    from ._formats import (
        dequantize_nvfp4, dequantize_per_tensor_fp8, quantize_mxfp8,
        quantize_nvfp4, quantize_per_tensor_fp8,
    )
    from ._linear import (
        int8_linear, quantize_and_rotate_rowwise, quantize_int8_rowwise, w4a8_int8_linear,
    )
    from ._rotary import (
        apply_rope, apply_rope_, apply_rope1, apply_rope1_,
        apply_rope_split_half, apply_rope_split_half_,
        apply_rope_split_half1, apply_rope_split_half1_,
        rms_rope, rms_rope_, rms_rope1, rms_rope1_,
        rms_rope_split_half, rms_rope_split_half_, rms_rope_split_half1, rms_rope_split_half1_,
    )
except ImportError as error:
    _TRITON_ERROR = f"ImportError: {error!s}"
else:
    _TRITON_ERROR = None
_TRITON_AVAILABLE = _TRITON_ERROR is None


def _na_rule(args):
    result = na3d_common_call_rule(args)
    q = args.get("q")
    if result.success and q is not None and q.shape[-1] > 128:
        return ValidationResult.fail("q", "head_dim > 128 not supported by triton na3d")
    return result


def _build_constraints():
    def param(*dtypes, dims=None):
        return ParamConstraint(
            dtypes=frozenset(dtypes),
            shape_rules=() if dims is None else (ExactDims(dims),),
        )

    standard = (torch.float32, torch.float16, torch.bfloat16)
    floating = param(*standard)
    matrix = param(*standard, dims=2)
    fp32 = param(torch.float32)
    fp8 = param(torch.float8_e4m3fn, torch.float8_e5m2)
    integer = param(int)

    def spec(*floats, cuda_only=False, minimum=None, rules=(), **params):
        return FunctionConstraints(
            params={**dict.fromkeys(floats, floating), **params},
            default_devices=frozenset(("cuda",) if cuda_only else ("cuda", "xpu")),
            min_compute_capability=minimum,
            call_rules=rules,
        )

    norm = spec("x", "scale", "shift")
    ops = {
        "adaln": norm,
        "rms_adaln": norm,
        "quantize_per_tensor_fp8": spec("x", scale=fp32, output_type=fp8),
        "dequantize_per_tensor_fp8": spec(x=fp8, scale=fp32, output_type=floating),
        "quantize_nvfp4": spec(cuda_only=True, x=matrix, per_tensor_scale=fp32),
        "quantize_mxfp8": spec(cuda_only=True, x=matrix),
        "dequantize_nvfp4": spec(
            cuda_only=True, minimum=(10, 0), qx=param(torch.uint8, dims=2),
            per_tensor_scale=fp32, block_scales=param(torch.float8_e4m3fn), output_type=floating,
        ),
        "int8_linear": spec(
            minimum=(8, 0), x=floating, weight=param(torch.int8), weight_scale=floating,
            out_dtype=floating, convrot=param(bool), convrot_groupsize=integer,
            input_act=param(str, type(None)),
        ),
        "w4a8_int8_linear": spec(
            minimum=(8, 0), x=floating, qdata=param(torch.int8, dims=2),
            s_rel=param(torch.float8_e4m3fn, torch.float32, dims=2),
            s_channel=param(torch.float32, dims=1), codebook=param(torch.float32, dims=1),
            correction=matrix, bias=floating, group_size=integer,
            convrot_groupsize=integer, out_dtype=floating,
        ),
        "quantize_int8_rowwise": spec("x", stochastic_rounding=integer),
        "quantize_and_rotate_rowwise": spec("x", "H", group_size=integer, stochastic_rounding=integer),
        "na3d": spec(
            cuda_only=True, minimum=(8, 0), rules=(_na_rule,),
            **dict.fromkeys(("q", "k", "v"), param(*standard, dims=6)),
        ),
    }
    for root, single, paired in (
        ("apply_rope", spec("x", "freqs_cis"), spec("xq", "xk", "freqs_cis")),
        ("rms_rope", spec("x", "freqs_cis", "scale"), spec("q", "k", "freqs_cis", "q_scale", "k_scale")),
    ):
        for style in ("", "_split_half"):
            for suffix in ("", "_"):
                ops[root + style + suffix] = paired
                ops[root + style + "1" + suffix] = single
    return ops


def _register():
    if not _TRITON_AVAILABLE:
        registry.mark_unavailable("triton", _TRITON_ERROR or "Triton not available")
    elif torch.cuda.is_available() or (hasattr(torch, "xpu") and torch.xpu.is_available()):
        registry.register("triton", sys.modules[__name__], _build_constraints())
    else:
        registry.mark_unavailable("triton", "Neither CUDA nor XPU available on this system")


_register()
