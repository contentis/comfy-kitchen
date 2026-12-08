from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import torch

import comfy_kitchen as ck
from ..scaled_mm_v2 import scaled_mm_v2
from ._layout import ScaledLayout, is_layout, register_matmul, scale_for
from .base import BaseLayoutParams, QuantizedTensor, aten, register_layout_op

logger = logging.getLogger(__name__)


class TensorCoreFP8Layout(ScaledLayout):
    MIN_SM_VERSION = (8, 9)

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        def _validate_tensor_fields(self):
            if isinstance(self.scale, torch.Tensor):
                object.__setattr__(self, "scale", self.scale.to(torch.float32, non_blocking=True))

    @classmethod
    def quantize(cls, tensor: torch.Tensor, scale: torch.Tensor | float | str | None = None,
                 dtype: torch.dtype = torch.float8_e4m3fn, **kwargs) -> tuple[torch.Tensor, Params]:
        scale = scale_for(tensor, scale, torch.finfo(dtype).max)
        return ck.quantize_per_tensor_fp8(tensor, scale, dtype), cls.Params(scale, tensor.dtype, tuple(tensor.shape))

    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        return ck.dequantize_per_tensor_fp8(qdata, params.scale, params.orig_dtype)

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
        return super().state_dict_tensors(qdata, params)


def _project(kind, a, b, bias, options):
    cls = TensorCoreFP8Layout
    if not (is_layout(a, cls) and is_layout(b, cls)):
        return NotImplemented
    right = b._qdata.t() if kind == "linear" else b._qdata
    try:
        result = scaled_mm_v2(a._qdata.contiguous(), right, a.params.scale, b.params.scale,
                              bias, options.get("out_dtype", a.dtype))
    except (RuntimeError, TypeError) as exc:
        if kind == "linear":
            logger.warning("FP8 _scaled_mm failed: %s, falling back to dequantization", exc)
        return NotImplemented
    if kind == "linear" and result.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        config = cls.Params(a.params.scale * b.params.scale, a.dtype, tuple(result.shape))
        return a._copy_with(result, config)
    return result


def _shape(op):
    @register_layout_op(op, TensorCoreFP8Layout)
    def apply(t, args, kwargs):
        data = op(t._qdata, *args[1:], **kwargs)
        return t._copy_with(data, replace(t.params, orig_shape=tuple(data.shape)))


register_matmul(TensorCoreFP8Layout, _project, transpose=None)
for _op in (aten.view.default, aten.reshape.default, aten.t.default):
    _shape(_op)
