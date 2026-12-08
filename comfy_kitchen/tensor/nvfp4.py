from __future__ import annotations

from dataclasses import dataclass

import torch

import comfy_kitchen as ck
from ..float_utils import F4_E2M1_MAX, F8_E4M3_MAX
from ._block import BlockLayout, register_block_projection
from ._layout import scale_for
from .base import BaseLayoutParams, QuantizedTensor


class TensorCoreNVFP4Layout(BlockLayout):
    format, block, pack = "NVFP4", 16, 2

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        block_scale: torch.Tensor
        transposed: bool = False

        def _tensor_fields(self):
            return ["scale", "block_scale"]

        def _validate_tensor_fields(self):
            if isinstance(self.scale, torch.Tensor):
                object.__setattr__(self, "scale", self.scale.to(torch.float32, non_blocking=True))

    @classmethod
    def quantize(cls, tensor: torch.Tensor, scale: torch.Tensor | float | str | None = None,
                 **kwargs) -> tuple[torch.Tensor, Params]:
        shape = cls._shape(tensor)
        factor = scale_for(tensor, scale, F4_E2M1_MAX * F8_E4M3_MAX)
        data, block_scale = ck.quantize_nvfp4(tensor, factor, pad_16x=cls.get_padded_shape(shape) != shape)
        return data, cls.Params(factor, tensor.dtype, shape, block_scale)

    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        return ck.dequantize_nvfp4(qdata, params.scale, params.block_scale, params.orig_dtype)

    @classmethod
    def get_plain_tensors(cls, qtensor: QuantizedTensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return qtensor._qdata, qtensor.params.scale, qtensor.params.block_scale

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
        return {"": qdata, "_scale": params.block_scale, "_scale_2": params.scale}


def _project(x, w, bias, dtype):
    a, b = x.params, w.params
    return ck.scaled_mm_nvfp4(x._qdata, w._qdata, a.scale, b.scale, a.block_scale, b.block_scale, bias, dtype)


register_block_projection(TensorCoreNVFP4Layout, _project, ("linear", "mm"))
