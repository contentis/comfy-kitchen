from __future__ import annotations

from dataclasses import dataclass

import torch

from .. import _dispatch
from ..backends.eager.svdquant import _INT4_GROUP_SIZE
from ._layout import ScaledLayout, register_weight_linear
from .base import BaseLayoutParams, QuantizedTensor


def _check_mode(mode):
    if mode not in ("int4", "int8"):
        raise ValueError(f"ConvRot W4A4 linear_dtype must be 'int4' or 'int8', got {mode!r}")


def quantize_convrot_w4a4_weight(weight: torch.Tensor, convrot_groupsize: int = 256,
                                quant_group_size: int = _INT4_GROUP_SIZE,
                                stochastic_rounding: int | None = 0) -> tuple[torch.Tensor, torch.Tensor]:
    return _dispatch("quantize_convrot_w4a4_weight", **locals())


def dequantize_convrot_w4a4_weight(qdata: torch.Tensor, scales: torch.Tensor, convrot_groupsize: int = 256,
                                  quant_group_size: int = _INT4_GROUP_SIZE,
                                  output_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return _dispatch("dequantize_convrot_w4a4_weight", **locals())


def convrot_w4a4_linear(x: torch.Tensor, qweight: torch.Tensor, wscales: torch.Tensor,
                        bias: torch.Tensor | None = None, convrot_groupsize: int = 256,
                        quant_group_size: int = _INT4_GROUP_SIZE, linear_dtype: str = "int4") -> torch.Tensor:
    _check_mode(linear_dtype)
    return _dispatch("convrot_w4a4_linear", **locals())


class TensorCoreConvRotW4A4Layout(ScaledLayout):
    MIN_SM_VERSION = (7, 5)
    QUANTIZES_INPUT = False

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        convrot_groupsize: int = 256
        quant_group_size: int = _INT4_GROUP_SIZE
        linear_dtype: str = "int4"
        transposed: bool = False

        def __post_init__(self):
            super().__post_init__()
            _check_mode(self.linear_dtype)

    @classmethod
    def quantize(cls, tensor: torch.Tensor, convrot_groupsize: int = 256,
                 quant_group_size: int = _INT4_GROUP_SIZE, stochastic_rounding: int | None = 0,
                 linear_dtype: str = "int4", **kwargs) -> tuple[torch.Tensor, Params]:
        _check_mode(linear_dtype)
        data, factor = quantize_convrot_w4a4_weight(tensor, convrot_groupsize, quant_group_size, stochastic_rounding)
        return data, cls.Params(factor, tensor.dtype, tuple(tensor.shape), convrot_groupsize,
                                quant_group_size, linear_dtype)

    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        return dequantize_convrot_w4a4_weight(qdata, params.scale, params.convrot_groupsize,
                                              params.quant_group_size, params.orig_dtype)

    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> dict[str, object]:
        p = qtensor.params
        return dict(convrot_groupsize=p.convrot_groupsize, quant_group_size=p.quant_group_size,
                    linear_dtype=p.linear_dtype)

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
        return super().state_dict_tensors(qdata, params)


def _project(x, weight, bias, options):
    return convrot_w4a4_linear(x, weight._qdata, weight.params.scale, bias,
                               **TensorCoreConvRotW4A4Layout.requantize_kwargs(weight))


register_weight_linear(TensorCoreConvRotW4A4Layout, _project,
                       rhs_error="ConvRot W4A4 GEMM expects RHS W.T. Use F.linear(x, W) or mm(x, W.t()).")
