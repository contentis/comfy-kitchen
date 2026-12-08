from __future__ import annotations

from dataclasses import dataclass

import torch

import comfy_kitchen as ck
from ..exceptions import NoCapableBackendError
from ..registry import registry
from ._layout import ScaledLayout, is_layout, register_matmul
from .base import BaseLayoutParams, QuantizedTensor, dequantize_args

_codes = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
_ops = torch.ops.comfy_kitchen


class TensorWiseINT8Layout(ScaledLayout):
    MIN_SM_VERSION = (7, 5)

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        is_weight: bool = True
        convrot: bool = False
        convrot_groupsize: int = 256
        transposed: bool = False

    @classmethod
    def quantize(cls, tensor: torch.Tensor, scale: torch.Tensor | float | str | None = None,
                 stochastic_rounding: int | None = 0, inplace_ops: bool = False, is_weight: bool = True,
                 per_channel: bool = False, convrot: bool = False, convrot_groupsize: int = 256,
                 **kwargs) -> tuple[torch.Tensor, Params]:
        if convrot:
            if not is_weight or not per_channel:
                missing = "is_weight" if not is_weight else "per_channel"
                raise ValueError(f"convrot is only supported when {missing} is True")
            args = dict(weight=tensor, group_size=convrot_groupsize, stochastic_rounding=stochastic_rounding)
            data, factor = ck._dispatch("quantize_int8_convrot_weight", **args)
        elif per_channel or not is_weight:
            data, factor = ck.quantize_int8_rowwise(tensor, stochastic_rounding)
        else:
            data, factor = ck.quantize_int8_tensorwise(tensor, scale, stochastic_rounding)
        return data, cls.Params(factor, tensor.dtype, tuple(tensor.shape), is_weight, convrot, convrot_groupsize)

    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        code = _codes.get(params.orig_dtype, 0)
        if params.convrot:
            out = _ops.dequantize_int8_convrot_weight_dtype(qdata, params.scale, params.convrot_groupsize, code)
        else:
            out = _ops.dequantize_int8_simple_dtype(qdata, params.scale, code)
        return out.to(params.orig_dtype)

    @classmethod
    def dequantize_embedding(cls, qdata: torch.Tensor, params: Params, indices: torch.Tensor) -> torch.Tensor:
        group = params.convrot_groupsize if params.convrot else 0
        return _ops.dequantize_int8_embedding(qdata, params.scale, indices, group,
                                              _codes.get(params.orig_dtype, 0)).to(params.orig_dtype)

    @classmethod
    def fused_rms_modulated(cls, x: torch.Tensor, weight: QuantizedTensor, bias: torch.Tensor | None,
                            norm_weight: torch.Tensor, norm_eps: float, modulation_scale: torch.Tensor):
        if not is_layout(weight, cls) or weight.params.transposed:
            return NotImplemented
        if norm_weight.numel() != x.shape[-1] or modulation_scale.numel() != x.shape[-1]:
            return NotImplemented
        p = weight.params
        data = weight._qdata.contiguous()
        if getattr(registry._thread_local, "backend_override", None) is None:
            options = dict(x=x, norm_weight=norm_weight, modulation_scale=modulation_scale,
                           weight=data, out_dtype=x.dtype)
            try:
                if registry.get_capable_backend("int8_linear_rms_modulated", options) == "eager":
                    return NotImplemented
            except NoCapableBackendError:
                return NotImplemented
        return ck.int8_linear_rms_modulated(x, norm_weight, norm_eps, modulation_scale, data, p.scale,
                                            bias, x.dtype, p.convrot, p.convrot_groupsize)

    @classmethod
    def linear_input_act(cls, weight: QuantizedTensor, x: torch.Tensor, bias=None, input_act=None,
                         input_act_weight=None, input_act_eps=0.0, residual=None, residual_scale=None):
        p = weight.params
        if p.transposed:
            return NotImplemented
        return ck.int8_linear(x, weight._qdata, p.scale, bias, x.dtype, p.convrot, p.convrot_groupsize,
                              input_act, input_act_weight, input_act_eps, residual, residual_scale)

    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> dict[str, object]:
        p = qtensor.params
        return dict(is_weight=p.is_weight, per_channel=p.is_weight and (p.convrot or p.scale.ndim > 0),
                    convrot=p.convrot, convrot_groupsize=p.convrot_groupsize)

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
        return super().state_dict_tensors(qdata, params)


def _project(kind, x, w, bias, options):
    if not is_layout(w, TensorWiseINT8Layout):
        return NotImplemented
    p, data = w.params, w._qdata
    if kind == "linear":
        if p.transposed:
            return NotImplemented
    elif not p.transposed:
        if p.convrot or p.scale.numel() != 1:
            return NotImplemented
        data = data.t()
    x = dequantize_args(x)
    dtype = options.get("out_dtype", x.dtype)
    if dtype not in _codes:
        raise ValueError(f"Unsupported INT8 output dtype: {dtype}")
    return _ops.int8_linear(x.contiguous(), data.contiguous(), p.scale, bias, _codes[dtype],
                            p.convrot, p.convrot_groupsize)


register_matmul(TensorWiseINT8Layout, _project)
