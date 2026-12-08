from typing import Optional

import torch
from packaging.version import parse
from torch.nn import functional as F

_TORCH_VERSION = parse(torch.__version__.split("+")[0])
TORCH_2_10 = parse("2.10.0")
_HAS_SCALED_MM_V2 = hasattr(F, "scaled_mm")
_IS_HIP_RUNTIME = getattr(torch.version, "hip", None) is not None

if _HAS_SCALED_MM_V2:
    from torch.nn.functional import ScalingType, SwizzleType
else:
    class ScalingType:
        TensorWise = "TensorWise"
        BlockWise1x16 = "BlockWise1x16"
        BlockWise1x32 = "BlockWise1x32"

    class SwizzleType:
        NO_SWIZZLE = "NO_SWIZZLE"
        SWIZZLE_32_4_4 = "SWIZZLE_32_4_4"


def has_scaled_mm_v2() -> bool:
    return _HAS_SCALED_MM_V2


def _hip_fp8_gemm(input, weight, scale_a, scale_b, bias, out_dtype,
                  scale_recipe_a, scale_recipe_b, swizzle_a, swizzle_b):
    from .backends import hip
    from .registry import registry

    if not (registry.is_available("hip") and hip.has_wmma() and input.device.type == "cuda"):
        return None
    operands = (weight, scale_a, scale_b) if bias is None else (weight, scale_a, scale_b, bias)
    if any(not torch.is_tensor(t) or t.device != input.device for t in operands):
        return None
    for tensor, recipe, swizzle, scale in (
        (input, scale_recipe_a, swizzle_a, scale_a), (weight, scale_recipe_b, swizzle_b, scale_b)
    ):
        if (tensor.ndim != 2 or tensor.dtype != torch.float8_e4m3fn
                or recipe != ScalingType.TensorWise
                or swizzle not in (None, SwizzleType.NO_SWIZZLE) or scale.numel() != 1):
            return None
    allowed = (torch.float16, torch.bfloat16, torch.float32)
    if input.size(1) % 16 or out_dtype not in allowed:
        return None
    if bias is not None and (bias.shape != (weight.size(1),) or bias.dtype not in allowed):
        return None
    return hip.scaled_mm_fp8(input, weight, scale_a, scale_b, bias, out_dtype)


def _scaled_mm_v2_torch(input, weight, scale_a, scale_b, bias=None, out_dtype=None,
                       scale_recipe_a=ScalingType.TensorWise, scale_recipe_b=ScalingType.TensorWise,
                       swizzle_a=SwizzleType.NO_SWIZZLE, swizzle_b=SwizzleType.NO_SWIZZLE):
    if has_scaled_mm_v2():
        return F.scaled_mm(input, weight, scale_a=scale_a, scale_b=scale_b,
            scale_recipe_a=scale_recipe_a, scale_recipe_b=scale_recipe_b,
            swizzle_a=swizzle_a, swizzle_b=swizzle_b, bias=bias,
            output_dtype=out_dtype, use_fast_accum=False)

    alpha = None
    if isinstance(scale_a, list):
        scale_a, global_a = scale_a
        scale_b, global_b = scale_b
        alpha = global_a * global_b
    out = torch._scaled_mm(input, weight, scale_a=scale_a, scale_b=scale_b,
                           out_dtype=out_dtype, bias=bias if alpha is None else None)
    if isinstance(out, tuple):
        out = out[0]
    if alpha is not None:
        out = out * alpha.to(out.dtype)
        if bias is not None:
            out = out + bias
    return out


def _scaled_mm_v2_hip(input, weight, scale_a, scale_b, bias=None, out_dtype=None,
                     scale_recipe_a=ScalingType.TensorWise, scale_recipe_b=ScalingType.TensorWise,
                     swizzle_a=SwizzleType.NO_SWIZZLE, swizzle_b=SwizzleType.NO_SWIZZLE):
    args = (input, weight, scale_a, scale_b, bias, out_dtype,
            scale_recipe_a, scale_recipe_b, swizzle_a, swizzle_b)
    result = _hip_fp8_gemm(*args)
    return _scaled_mm_v2_torch(*args) if result is None else result


def scaled_mm_v2(input: torch.Tensor, weight: torch.Tensor, scale_a: torch.Tensor,
                 scale_b: torch.Tensor, bias: torch.Tensor | None = None,
                 out_dtype: torch.dtype | None = None,
                 scale_recipe_a=ScalingType.TensorWise, scale_recipe_b=ScalingType.TensorWise,
                 swizzle_a: Optional['SwizzleType'] = SwizzleType.NO_SWIZZLE,
                 swizzle_b: Optional['SwizzleType'] = SwizzleType.NO_SWIZZLE) -> torch.Tensor:
    implementation = _scaled_mm_v2_hip if _IS_HIP_RUNTIME else _scaled_mm_v2_torch
    return implementation(input, weight, scale_a, scale_b, bias, out_dtype,
                          scale_recipe_a, scale_recipe_b, swizzle_a, swizzle_b)


def get_pytorch_version_info() -> dict[str, str | bool]:
    cuda = torch.cuda.is_available()
    return dict(torch_version=torch.__version__, parsed_version=str(_TORCH_VERSION),
                has_scaled_mm_v2=has_scaled_mm_v2(), cuda_available=cuda,
                cuda_version=torch.version.cuda if cuda else None)
