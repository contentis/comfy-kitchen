from __future__ import annotations

from dataclasses import dataclass

import torch

import comfy_kitchen as ck
from ._block import BlockLayout, register_block_projection
from .base import BaseLayoutParams


class TensorCoreMXFP8Layout(BlockLayout):
    format, block = "MXFP8", 32

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        transposed: bool = False

    @classmethod
    def quantize(cls, tensor: torch.Tensor, **kwargs) -> tuple[torch.Tensor, Params]:
        shape = cls._shape(tensor)
        data, scales = ck.quantize_mxfp8(tensor, cls.get_padded_shape(shape) != shape)
        return data, cls.Params(scales, tensor.dtype, shape)

    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        return ck.dequantize_mxfp8(qdata, params.scale, params.orig_dtype)

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
        return super().state_dict_tensors(qdata, params)


def _project(x, w, bias, dtype):
    return ck.scaled_mm_mxfp8(x._qdata, w._qdata, x.params.scale, w.params.scale, bias, dtype)


register_block_projection(TensorCoreMXFP8Layout, _project, ("linear", "mm", "addmm"))
