from __future__ import annotations

from dataclasses import dataclass

import torch

import comfy_kitchen as ck
from ..float_utils import unpack_uint4
from ._layout import register_weight_linear
from .base import BaseLayoutParams, QuantizedLayout, QuantizedTensor


class TensorCoreAWQW4A16Layout(QuantizedLayout):
    QUANTIZES_INPUT = False

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        zeros: torch.Tensor
        group_size: int = 64
        transposed: bool = False

        def _tensor_fields(self):
            return ["scale", "zeros"]

    @classmethod
    def quantize(cls, tensor: torch.Tensor, **kwargs):
        raise NotImplementedError("AWQ W4A16 requires offline calibration. Load pre-quantized tensors via `from_state_dict` instead.")

    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        n, half = qdata.shape
        levels = unpack_uint4(qdata.contiguous().view(torch.uint8), hi_first=False)
        groups = levels.reshape(n, -1, params.group_size).to(params.orig_dtype)
        return ((groups - 8) * params.scale.T[..., None] + params.zeros.T[..., None]).reshape(n, 2 * half)

    @classmethod
    def get_plain_tensors(cls, qtensor: QuantizedTensor):
        return qtensor._qdata, qtensor.params.scale, qtensor.params.zeros

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
        return {"": qdata, "_scale": params.scale, "_zeros": params.zeros}


def _project(x, w, bias, options):
    return ck.gemv_awq_w4a16(x, *TensorCoreAWQW4A16Layout.get_plain_tensors(w), bias, w.params.group_size)


register_weight_linear(TensorCoreAWQW4A16Layout, _project,
                       rhs_error="AWQ W4A16 GEMM expects the RHS to be W.T (stored W). Use F.linear(x, W) or mm(x, W.t()).")
